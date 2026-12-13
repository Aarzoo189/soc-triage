"""Part C evaluation - how good is the HDBSCAN clustering?

Evaluates the selected clustering (template_clusters.csv) against
  * reference points: one group (baseline), one group per template (ceiling) and
    random clusterings with the same cluster sizes,
  * the earlier method (UMAP -> HDBSCAN, min_cluster_size=15, min_samples=5),
  * KMeans and agglomerative clustering with the same number of clusters,
on four kinds of evidence:
  external  - agreement with attack_phase, weighted by alerts (purity, homogeneity,
              completeness, V-measure, NMI, ARI)
  triage    - attack-vs-benign separation and how much of each attack phase lands in
              clusters that phase dominates
  internal  - label-free cohesion/separation of the templates (silhouette, DBCV)
  stability - agreement with itself under template subsampling and nearby parameters

attack_phase is a time-window label (an alert inside an attack window takes that
attack's name whatever caused it), so external scores measure agreement with the
windows, not with true attack membership.

Run:  python part_c_evaluate.py      (after part_c_cluster.py)
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.special import comb
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score, v_measure_score

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
import hdbscan  # noqa: E402
import umap  # noqa: E402

from common import (ALERT_TEMPLATE_IDS, ALERTS_PARQUET, EVAL_DIR, PART_C_REPORT, SEED,
                    TEMPLATE_CLUSTERS_CSV, TEMPLATE_EMBEDDINGS, TEMPLATE_PHASE_COUNTS,
                    TEMPLATE_UMAP)

N_RANDOM = 200
N_SUBSAMPLE = 100
N_SUBSAMPLE_UMAP = 30
SUBSAMPLE_FRACTION = 0.9
EARLIER_METHOD = dict(min_cluster_size=15, min_samples=5)
NON_ATTACK = {"benign", "unknown"}


# ---------------------------------------------------------------- external metrics

def contingency(labels_a, labels_b, weights):
    """Weighted contingency table between two template labelings."""
    _, a = np.unique(labels_a, return_inverse=True)
    _, b = np.unique(labels_b, return_inverse=True)
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), weights)
    return table


def entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum())


def scores_from_contingency(table):
    """ARI, homogeneity, completeness, V-measure and NMI from a cluster x class table."""
    n = table.sum()
    rows, cols = table.sum(axis=1), table.sum(axis=0)
    sum_ij = comb(table, 2).sum()
    sum_a, sum_b = comb(rows, 2).sum(), comb(cols, 2).sum()
    expected = sum_a * sum_b / comb(n, 2)
    max_index = (sum_a + sum_b) / 2
    ari = 1.0 if max_index == expected else (sum_ij - expected) / (max_index - expected)

    nz = table > 0
    mi = float((table[nz] / n * np.log(table[nz] * n / np.outer(rows, cols)[nz])).sum())
    h_cluster, h_class = entropy(rows), entropy(cols)
    homogeneity = 1.0 if h_class == 0 else mi / h_class
    completeness = 1.0 if h_cluster == 0 else mi / h_cluster
    v = 0.0 if homogeneity + completeness == 0 else 2 * homogeneity * completeness / (homogeneity + completeness)
    nmi = 0.0 if h_cluster + h_class == 0 else 2 * mi / (h_cluster + h_class)
    return {"ari": float(ari), "homogeneity": homogeneity, "completeness": completeness,
            "v_measure": v, "nmi": nmi}


def external_metrics(labels, phase_counts, attack_cols):
    """Alert-weighted agreement with attack_phase. Noise (-1) counts as one group."""
    clusters = np.unique(labels)
    table = np.stack([phase_counts[labels == c].sum(axis=0) for c in clusters])
    n = table.sum()
    noise = clusters == -1
    clustered = table[~noise]

    out = {
        "n_clusters": int((~noise).sum()),
        "noise_templates": int((labels == -1).sum()),
        "noise_alert_share": float(table[noise].sum() / n),
        "purity_clustered": float(clustered.max(axis=1).sum() / clustered.sum()),
        "purity_all": float(table.max(axis=1).sum() / n),
    }
    out.update(scores_from_contingency(table))

    # attack-vs-benign: each cluster predicts its majority side; noise predicts benign
    attack = table[:, attack_cols].sum(axis=1)
    benign = table.sum(axis=1) - attack
    predicts_attack = (attack > benign) & ~noise
    tp = attack[predicts_attack].sum()
    fp = benign[predicts_attack].sum()
    fn = attack[~predicts_attack].sum()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    out.update({
        "attack_precision": float(precision),
        "attack_recall": float(recall),
        "attack_f1": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
    })
    return out


def per_phase_coverage(labels, phase_counts, phases):
    """For each phase: share of its alerts in clusters that phase dominates."""
    clusters = [c for c in np.unique(labels) if c != -1]
    table = np.stack([phase_counts[labels == c].sum(axis=0) for c in clusters])
    dominant = table.argmax(axis=1)
    totals = phase_counts.sum(axis=0)
    rows = []
    for j, phase in enumerate(phases):
        in_own = table[dominant == j, j].sum()
        rows.append({"attack_phase": phase, "alerts": int(totals[j]),
                     "clusters_dominated": int((dominant == j).sum()),
                     "share_in_own_clusters": float(in_own / totals[j])})
    return pd.DataFrame(rows).sort_values("alerts", ascending=False)


# ---------------------------------------------------------------- internal metrics

def internal_metrics(X, labels):
    """Label-free cosine silhouette on the templates (unweighted), noise excluded.
    DBCV is only available for HDBSCAN runs, from the fitted clusterer."""
    keep = labels != -1
    k = len(np.unique(labels[keep]))
    out = {"silhouette_cosine": float("nan")}
    if 2 <= k < keep.sum():
        out["silhouette_cosine"] = float(silhouette_score(X[keep], labels[keep], metric="cosine"))
    return out


# ---------------------------------------------------------------- stability

def run_hdbscan(X, min_cluster_size, min_samples):
    return hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                           metric="euclidean", cluster_selection_method="eom",
                           gen_min_span_tree=True).fit(X)


def pairwise_agreement(ref, other, weights):
    """Template-level ARI and alert-weighted ARI between two labelings."""
    return (float(adjusted_rand_score(ref, other)),
            scores_from_contingency(contingency(ref, other, weights))["ari"])


def subsample_stability(ref_labels, weights, fit_fn, n_runs, rng):
    rows = []
    n = len(ref_labels)
    for run in range(n_runs):
        idx = np.sort(rng.choice(n, int(round(SUBSAMPLE_FRACTION * n)), replace=False))
        labels = fit_fn(idx, run)
        ari_t, ari_a = pairwise_agreement(ref_labels[idx], labels, weights[idx])
        rows.append({"run": run, "ari_templates": ari_t, "ari_alerts": ari_a,
                     "n_clusters": len(set(labels)) - (1 if -1 in labels else 0)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main

def main():
    t0 = time.time()
    os.makedirs(EVAL_DIR, exist_ok=True)
    rng = np.random.RandomState(SEED)

    E = np.load(TEMPLATE_EMBEDDINGS).astype(np.float64)
    U = np.load(TEMPLATE_UMAP).astype(np.float64)
    templates = pd.read_csv(TEMPLATE_CLUSTERS_CSV, keep_default_na=False)
    phase_df = pd.read_csv(TEMPLATE_PHASE_COUNTS, index_col=0)
    with open(PART_C_REPORT, encoding="utf-8") as f:
        part_c = json.load(f)

    phases = phase_df.columns.to_numpy()
    phase_counts = phase_df.to_numpy().astype(np.float64)
    weights = phase_counts.sum(axis=1)
    attack_cols = np.array([p not in NON_ATTACK for p in phases])
    n_templates = len(E)
    selected = templates["cluster"].to_numpy()
    sel = part_c["selected"]
    k = sel["n_clusters"]
    assert part_c["selected"]["space"] == "embedding", "evaluation assumes the embedding-space selection"

    # cross-check the contingency-based scores against sklearn on the full alert arrays
    alert_template_ids = np.load(ALERT_TEMPLATE_IDS)
    alert_phase = pd.read_parquet(ALERTS_PARQUET, columns=["attack_phase"])["attack_phase"].to_numpy()
    sel_ext = external_metrics(selected, phase_counts, attack_cols)
    alert_clusters = selected[alert_template_ids]
    assert np.isclose(sel_ext["ari"], adjusted_rand_score(alert_phase, alert_clusters))
    assert np.isclose(sel_ext["v_measure"], v_measure_score(alert_phase, alert_clusters))
    del alert_phase, alert_clusters

    # ---- configurations compared
    earlier = run_hdbscan(U, **EARLIER_METHOD)
    selected_fit = run_hdbscan(E, sel["min_cluster_size"], sel["min_samples"])
    assert (selected_fit.labels_ == selected).all(), "re-fit does not reproduce template_clusters.csv"
    configs = {
        "HDBSCAN on embeddings (selected)": (selected, float(selected_fit.relative_validity_)),
        "UMAP -> HDBSCAN, mcs=15, ms=5 (earlier method)": (earlier.labels_, float(earlier.relative_validity_)),
        f"KMeans k={k}": (KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(E), float("nan")),
        f"Agglomerative k={k}, cosine, average": (
            AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(E),
            float("nan")),
        "Baseline: one group": (np.zeros(n_templates, dtype=int), float("nan")),
        "Ceiling: one group per template": (np.arange(n_templates), float("nan")),
    }
    rows = []
    for name, (labels, dbcv) in configs.items():
        row = {"configuration": name, **external_metrics(labels, phase_counts, attack_cols),
               **internal_metrics(E, labels)}
        row["dbcv_relative_validity"] = dbcv
        rows.append(row)

    # random clusterings: shuffle which template goes to which cluster, sizes kept
    random_rows = [external_metrics(rng.permutation(selected), phase_counts, attack_cols)
                   for _ in range(N_RANDOM)]
    random_df = pd.DataFrame(random_rows)
    rand = {"configuration": f"Random, same cluster sizes (mean of {N_RANDOM})",
            **random_df.mean(numeric_only=True).to_dict()}
    rows.insert(2, rand)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(os.path.join(EVAL_DIR, "comparison.csv"), index=False)
    random_df.to_csv(os.path.join(EVAL_DIR, "random_baseline_runs.csv"), index=False)

    # share of random runs that match or beat the selected clustering
    p_random = {m: float((random_df[m] >= sel_ext[m]).mean())
                for m in ("purity_clustered", "v_measure", "ari", "attack_f1")}

    # ---- per-phase coverage (rare attacks)
    coverage = per_phase_coverage(selected, phase_counts, phases)
    coverage.to_csv(os.path.join(EVAL_DIR, "per_phase_coverage.csv"), index=False)

    # ---- stability: subsampling
    stab_sel = subsample_stability(
        selected, weights,
        lambda idx, run: run_hdbscan(E[idx], sel["min_cluster_size"], sel["min_samples"]).labels_,
        N_SUBSAMPLE, rng)

    def fit_umap_subsample(idx, run):
        Z = umap.UMAP(n_neighbors=30, min_dist=0.0, n_components=10, metric="euclidean",
                      random_state=run).fit_transform(E[idx]).astype(np.float64)
        return run_hdbscan(Z, **EARLIER_METHOD).labels_

    stab_umap = subsample_stability(earlier.labels_, weights, fit_umap_subsample,
                                    N_SUBSAMPLE_UMAP, rng)
    stab_sel.assign(configuration="selected").to_csv(
        os.path.join(EVAL_DIR, "stability_subsample_selected.csv"), index=False)
    stab_umap.assign(configuration="earlier_umap").to_csv(
        os.path.join(EVAL_DIR, "stability_subsample_earlier_umap.csv"), index=False)

    # ---- stability: nearby parameters
    sens = []
    for mcs in (2, 3, 4, 5, 6):
        for ms in (1, 2, 3):
            labels = run_hdbscan(E, mcs, ms).labels_
            ari_t, ari_a = pairwise_agreement(selected, labels, weights)
            ext = external_metrics(labels, phase_counts, attack_cols)
            sens.append({"min_cluster_size": mcs, "min_samples": ms,
                         "n_clusters": ext["n_clusters"], "noise_alert_share": ext["noise_alert_share"],
                         "purity_clustered": ext["purity_clustered"], "v_measure": ext["v_measure"],
                         "ari_vs_selected_templates": ari_t, "ari_vs_selected_alerts": ari_a})
    sens_df = pd.DataFrame(sens)
    sens_df.to_csv(os.path.join(EVAL_DIR, "parameter_sensitivity.csv"), index=False)

    # ---- cluster members, for reading the clusters
    members = (templates.sort_values(["cluster", "n_alerts"], ascending=[True, False])
               [["cluster", "n_alerts", "dominant_phase", "dominant_phase_share", "title",
                 "signature", "component_category"]])
    members.to_csv(os.path.join(EVAL_DIR, "cluster_members.csv"), index=False)

    report = {
        "note": "attack_phase is a time-window label; external scores measure agreement with attack windows.",
        "selected": sel,
        "comparison": comparison.to_dict(orient="records"),
        "share_of_random_runs_matching_or_beating_selected": p_random,
        "stability_subsample_selected": stab_sel[["ari_templates", "ari_alerts", "n_clusters"]].describe().to_dict(),
        "stability_subsample_earlier_umap": stab_umap[["ari_templates", "ari_alerts", "n_clusters"]].describe().to_dict(),
    }
    with open(os.path.join(EVAL_DIR, "evaluation_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=float)

    # ---- console summary
    pd.set_option("display.width", 200)
    cols = ["configuration", "n_clusters", "noise_alert_share", "purity_clustered", "v_measure",
            "nmi", "ari", "attack_precision", "attack_recall", "silhouette_cosine", "dbcv_relative_validity"]
    print(comparison[cols].round(3).to_string(index=False))
    print(f"\nrandom runs (of {N_RANDOM}) matching or beating the selected clustering: {p_random}")
    print("\nper-phase coverage (share of a phase's alerts in clusters it dominates):")
    print(coverage.round(3).to_string(index=False))
    for name, df in (("selected", stab_sel), ("earlier UMAP method", stab_umap)):
        print(f"\nsubsample stability, {name} ({len(df)} runs, {SUBSAMPLE_FRACTION:.0%} of templates): "
              f"ARI templates median {df['ari_templates'].median():.3f} "
              f"[{df['ari_templates'].quantile(.05):.3f}-{df['ari_templates'].quantile(.95):.3f}], "
              f"ARI alerts median {df['ari_alerts'].median():.3f} "
              f"[{df['ari_alerts'].quantile(.05):.3f}-{df['ari_alerts'].quantile(.95):.3f}], "
              f"clusters {df['n_clusters'].min()}-{df['n_clusters'].max()}")
    print("\nparameter sensitivity around the selected setting:")
    print(sens_df.round(3).to_string(index=False))
    print(f"\nsaved to {EVAL_DIR} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
