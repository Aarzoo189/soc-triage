"""Part C - fair comparison of clustering methods (supersedes the k-borrowing comparison).

The earlier comparison (part_c_evaluate.py) gave KMeans and agglomerative clustering the
number of clusters HDBSCAN found, and computed the silhouette without HDBSCAN's noise
points. Here every method is treated the same way:

  * each method chooses its own setting without labels:
      HDBSCAN         - the Part C rule (highest DBCV, noise under 1% of alerts)
      KMeans          - k in 10..80 with the highest cosine silhouette
      Agglomerative   - same k range and rule (cosine distance, average linkage)
  * the silhouette uses all 165 templates for every method; an HDBSCAN noise template
    counts as its own cluster (silhouette 0 by convention). The noise-excluded value is
    also reported, marked as such.
  * agreement with the attack-phase labels is reported two ways:
      alert-weighted  - every alert counts (dominated by the large scanning templates)
      template-level  - every template counts once, labelled with its dominant phase
  * 95% intervals: 1,000 bootstrap resamples of templates (labels kept fixed)

Labels are used only for grading, never for choosing. Writes evaluation/fair_comparison.csv
and evaluation/fair_k_selection.csv.

Run:  python part_c_fair_comparison.py      (after part_c_cluster.py)
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score, v_measure_score

warnings.filterwarnings("ignore")

from common import EVAL_DIR, PART_C_REPORT, SEED, TEMPLATE_CLUSTERS_CSV, TEMPLATE_EMBEDDINGS, TEMPLATE_PHASE_COUNTS  # noqa: E402
from part_c_evaluate import scores_from_contingency  # noqa: E402

K_RANGE = range(10, 81)
N_BOOT = 1000


def singleton_noise(labels):
    """HDBSCAN noise (-1) -> one cluster per noise template."""
    out = labels.copy()
    nxt = labels.max() + 1
    for i in np.flatnonzero(labels == -1):
        out[i] = nxt
        nxt += 1
    return out


def metrics(labels, X, phase_counts, dominant, weights, phases):
    lab = singleton_noise(labels)
    if len(np.unique(lab)) >= len(lab):  # every template alone: silhouette undefined
        sil_all = np.full(len(lab), np.nan)
    else:
        sil_all = silhouette_samples(X, lab, metric="cosine")
    sizes = pd.Series(lab).map(pd.Series(lab).value_counts()).to_numpy()
    sil_all[sizes == 1] = 0.0  # silhouette of a singleton is 0 by convention
    alert = scores_from_contingency(np.stack([phase_counts[lab == c].sum(axis=0) for c in np.unique(lab)]))
    return {
        "silhouette_all_templates": float(sil_all.mean()),
        "ari_alerts": alert["ari"], "v_measure_alerts": alert["v_measure"],
        "ari_templates": float(adjusted_rand_score(dominant, lab)),
        "v_measure_templates": float(v_measure_score(dominant, lab)),
    }, sil_all


def bootstrap(labels, X, phase_counts, dominant, sil_all, rng):
    lab = singleton_noise(labels)
    n = len(lab)
    rows = []
    for _ in range(N_BOOT):
        i = rng.choice(n, n)
        alert = scores_from_contingency(np.stack([phase_counts[i][lab[i] == c].sum(axis=0) for c in np.unique(lab[i])]))
        rows.append({"silhouette_all_templates": sil_all[i].mean(), "ari_alerts": alert["ari"],
                     "v_measure_alerts": alert["v_measure"],
                     "ari_templates": adjusted_rand_score(dominant[i], lab[i]),
                     "v_measure_templates": v_measure_score(dominant[i], lab[i])})
    b = pd.DataFrame(rows)
    return {f"{c}_ci": (float(b[c].quantile(0.025)), float(b[c].quantile(0.975))) for c in b.columns}


def main():
    X = np.load(TEMPLATE_EMBEDDINGS).astype(np.float64)
    templates = pd.read_csv(TEMPLATE_CLUSTERS_CSV, keep_default_na=False).sort_values("template_id")
    phase_df = pd.read_csv(TEMPLATE_PHASE_COUNTS, index_col=0)
    phase_counts = phase_df.to_numpy().astype(np.float64)
    phases = phase_df.columns.to_numpy()
    dominant = phases[phase_counts.argmax(axis=1)]
    weights = phase_counts.sum(axis=1)

    # ---- label-free choice of k for KMeans and agglomerative
    sel_rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(X)
        ag = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(X)
        sel_rows.append({"k": k, "kmeans_silhouette": silhouette_score(X, km, metric="cosine"),
                         "agglomerative_silhouette": silhouette_score(X, ag, metric="cosine")})
    sel = pd.DataFrame(sel_rows)
    k_km = int(sel.loc[sel["kmeans_silhouette"].idxmax(), "k"])
    k_ag = int(sel.loc[sel["agglomerative_silhouette"].idxmax(), "k"])

    with open(PART_C_REPORT, encoding="utf-8") as f:
        hd = json.load(f)["selected"]
    configs = {
        f"HDBSCAN (DBCV rule: mcs={hd['min_cluster_size']}, ms={hd['min_samples']})": templates["cluster"].to_numpy(),
        f"KMeans (silhouette rule: k={k_km})": KMeans(n_clusters=k_km, n_init=20, random_state=SEED).fit_predict(X),
        f"Agglomerative (silhouette rule: k={k_ag})": AgglomerativeClustering(
            n_clusters=k_ag, metric="cosine", linkage="average").fit_predict(X),
        "KMeans (k=33, as in the earlier comparison)": KMeans(n_clusters=33, n_init=20, random_state=SEED).fit_predict(X),
        "Agglomerative (k=33, as in the earlier comparison)": AgglomerativeClustering(
            n_clusters=33, metric="cosine", linkage="average").fit_predict(X),
        "Ceiling: one group per template": np.arange(len(X)),
    }
    rng = np.random.RandomState(SEED)
    rows = []
    for name, labels in configs.items():
        m, sil_all = metrics(labels, X, phase_counts, dominant, weights, phases)
        noise = labels == -1
        row = {"configuration": name, "clusters": int(len(set(labels[~noise]))), "noise_templates": int(noise.sum()),
               "noise_alert_share": float(weights[noise].sum() / weights.sum()), **m}
        if noise.any():
            row["silhouette_noise_excluded"] = float(silhouette_score(X[~noise], labels[~noise], metric="cosine"))
        if name.startswith("Ceiling"):
            row["silhouette_all_templates"] = np.nan  # undefined: every template alone
        else:
            row.update(bootstrap(labels, X, phase_counts, dominant, sil_all, rng))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(EVAL_DIR, "fair_comparison.csv"), index=False)
    sel.to_csv(os.path.join(EVAL_DIR, "fair_k_selection.csv"), index=False)

    pd.set_option("display.width", 250)
    cols = ["configuration", "clusters", "noise_templates", "silhouette_all_templates", "ari_alerts", "v_measure_alerts",
            "ari_templates", "v_measure_templates"]
    print(out[cols].round(3).to_string(index=False))
    for c in ["silhouette_all_templates", "ari_templates", "v_measure_templates", "ari_alerts"]:
        print(c, {r["configuration"][:28]: tuple(round(v, 3) for v in r[f"{c}_ci"]) for _, r in out.iterrows()
                  if isinstance(r.get(f"{c}_ci"), tuple)})


if __name__ == "__main__":
    main()
