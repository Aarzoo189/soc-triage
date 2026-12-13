"""Part C - unsupervised clustering of alert templates with HDBSCAN.

Clusters the distinct templates from Part B and maps every alert to its template's
cluster. The setting is chosen by a label-free rule (see select_setting); purity
against attack_phase is computed for every setting but only reported, never used to
choose. Two reference points are reported with it:
  baseline - purity of putting every alert in one group (largest phase's share)
  ceiling  - purity of leaving every template as its own group (no clustering)

Run:  python part_c_cluster.py
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import json
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
import hdbscan  # noqa: E402
import umap  # noqa: E402

from common import (ALERT_CLUSTER_LABELS, ALERT_TEMPLATE_IDS, CLUSTER_SUMMARY_CSV,
                    PART_C_REPORT, SEED, SWEEP_CSV, TEMPLATE_CLUSTERS_CSV,
                    TEMPLATE_EMBEDDINGS, TEMPLATE_PHASE_COUNTS, TEMPLATE_UMAP,
                    TEMPLATES_CSV)

# Space the final clustering runs in: "embedding" (the 413-d unit vectors) or "umap".
# With only a few hundred templates there is no scale reason to reduce dimensions, and
# UMAP merges templates the embedding keeps apart, so the embedding is the default.
# The UMAP space is still swept and written to cluster_sweep.csv for comparison.
SELECT_SPACE = "embedding"
MAX_NOISE_ALERT_SHARE = 0.01

MIN_CLUSTER_SIZES = (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30)
MIN_SAMPLES = (1, 2, 5)
UMAP_PARAMS = dict(n_neighbors=30, min_dist=0.0, n_components=10, metric="euclidean",
                   random_state=SEED)


def purity_stats(labels, phase_counts):
    """Size-weighted purity over clustered (non-noise) alerts, and noise shares."""
    n_alerts = phase_counts.sum()
    noise = labels == -1
    clustered = phase_counts[~noise].sum()
    dominant = sum(phase_counts[labels == c].sum(axis=0).max() for c in set(labels) if c != -1)
    return {
        "n_clusters": len(set(labels)) - (1 if noise.any() else 0),
        "noise_templates": int(noise.sum()),
        "noise_alert_share": float(phase_counts[noise].sum() / n_alerts),
        "purity": float(dominant / clustered) if clustered else float("nan"),
    }


def sweep(space_name, X, phase_counts):
    rows = []
    for min_samples in MIN_SAMPLES:
        for mcs in MIN_CLUSTER_SIZES:
            clusterer = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=min_samples,
                                        metric="euclidean", cluster_selection_method="eom",
                                        gen_min_span_tree=True).fit(X)
            stats = purity_stats(clusterer.labels_, phase_counts)
            # relative_validity_ is hdbscan's fast approximation of DBCV
            dbcv = float(clusterer.relative_validity_) if stats["n_clusters"] >= 2 else float("nan")
            rows.append({"space": space_name, "min_cluster_size": mcs, "min_samples": min_samples,
                         **stats, "dbcv": dbcv})
    return rows


def select_setting(sweep_df):
    """Label-free choice: highest DBCV among settings in SELECT_SPACE that give at
    least two clusters and leave under MAX_NOISE_ALERT_SHARE of alerts unclustered."""
    ok = sweep_df[(sweep_df["space"] == SELECT_SPACE) & (sweep_df["n_clusters"] >= 2)
                  & (sweep_df["noise_alert_share"] < MAX_NOISE_ALERT_SHARE)]
    assert len(ok), "no setting satisfies the selection rule"
    return ok.sort_values(["dbcv", "min_cluster_size"], ascending=[False, True]).iloc[0]


def main():
    t0 = time.time()
    embeddings = np.load(TEMPLATE_EMBEDDINGS).astype(np.float64)
    templates = pd.read_csv(TEMPLATES_CSV, keep_default_na=False)
    phase_df = pd.read_csv(TEMPLATE_PHASE_COUNTS, index_col=0)
    alert_template_ids = np.load(ALERT_TEMPLATE_IDS)

    phases = phase_df.columns.to_numpy()
    phase_counts = phase_df.to_numpy()
    n_templates, n_alerts = len(embeddings), int(phase_counts.sum())
    assert len(templates) == len(phase_df) == n_templates
    assert (phase_df.index.to_numpy() == np.arange(n_templates)).all()
    assert len(alert_template_ids) == n_alerts
    assert (np.bincount(alert_template_ids, minlength=n_templates) == phase_counts.sum(axis=1)).all()

    baseline = phase_counts.sum(axis=0).max() / n_alerts
    ceiling = phase_counts.max(axis=1).sum() / n_alerts
    print(f"{n_templates} templates covering {n_alerts:,} alerts")
    print(f"baseline purity (one group): {baseline:.2%}   ceiling (one group per template): {ceiling:.2%}")

    template_umap = umap.UMAP(**UMAP_PARAMS).fit_transform(embeddings).astype(np.float64)
    np.save(TEMPLATE_UMAP, template_umap)
    spaces = {"embedding": embeddings, "umap": template_umap}

    sweep_df = pd.DataFrame([row for name, X in spaces.items() for row in sweep(name, X, phase_counts)])
    sweep_df.to_csv(SWEEP_CSV, index=False)

    chosen = select_setting(sweep_df)
    mcs, min_samples = int(chosen["min_cluster_size"]), int(chosen["min_samples"])
    print(f"\nselected (label-free): space={SELECT_SPACE}  min_cluster_size={mcs}  "
          f"min_samples={min_samples}  DBCV={chosen['dbcv']:.3f}")

    clusterer = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=min_samples, metric="euclidean",
                                cluster_selection_method="eom").fit(spaces[SELECT_SPACE])
    template_labels = clusterer.labels_
    stats = purity_stats(template_labels, phase_counts)
    assert stats["n_clusters"] == chosen["n_clusters"] and np.isclose(stats["purity"], chosen["purity"])

    alert_labels = template_labels[alert_template_ids].astype(np.int32)
    np.save(ALERT_CLUSTER_LABELS, alert_labels)

    templates["cluster"] = template_labels
    templates.to_csv(TEMPLATE_CLUSTERS_CSV, index=False)

    summary = []
    for cluster in sorted(set(template_labels)):
        members = template_labels == cluster
        counts = phase_counts[members].sum(axis=0)
        size = int(counts.sum())
        top = templates[members].sort_values("n_alerts", ascending=False)
        summary.append({
            "cluster": "NOISE" if cluster == -1 else int(cluster),
            "n_templates": int(members.sum()),
            "size": size,
            "pct_of_dataset": round(size / n_alerts * 100, 3),
            "dominant_attack_phase": phases[counts.argmax()],
            "dominant_pct": round(counts.max() / size * 100, 2),
            "top_titles": " || ".join(top["title"].head(3)),
            "attack_phase_distribution": json.dumps(
                {p: int(c) for p, c in zip(phases, counts) if c > 0}),
        })
    summary_df = pd.DataFrame(summary)
    assert summary_df["size"].sum() == n_alerts == len(alert_labels)
    summary_df.to_csv(CLUSTER_SUMMARY_CSV, index=False)

    report = {
        "n_templates": n_templates,
        "n_alerts": n_alerts,
        "baseline_purity": float(baseline),
        "ceiling_purity": float(ceiling),
        "selection_rule": (f"max DBCV in '{SELECT_SPACE}' space with >=2 clusters and "
                           f"<{MAX_NOISE_ALERT_SHARE:.0%} of alerts as noise"),
        "selected": {"space": SELECT_SPACE, "min_cluster_size": mcs, "min_samples": min_samples,
                     "dbcv": float(chosen["dbcv"]), **stats},
        "umap_params": {k: v for k, v in UMAP_PARAMS.items()},
    }
    with open(PART_C_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"clusters: {stats['n_clusters']}   unclustered templates: {stats['noise_templates']} "
          f"({stats['noise_alert_share']:.2%} of alerts)")
    print(f"size-weighted purity over clustered alerts: {stats['purity']:.2%}\n")
    shown = summary_df.sort_values("size", ascending=False).head(12)
    for _, r in shown.iterrows():
        print(f"  {str(r['cluster']):>5}  {r['size']:>9,} ({r['pct_of_dataset']:5.2f}%)  "
              f"{r['n_templates']:>3} tpl  {r['dominant_attack_phase']:>8} {r['dominant_pct']:5.1f}%  "
              f"{r['top_titles'][:60]}")
    print(f"\nsaved sweep, template clusters, alert labels and summary in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
