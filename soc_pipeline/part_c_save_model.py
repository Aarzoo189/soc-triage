"""Part C - save the selected HDBSCAN model for assigning new alert templates.

part_c_cluster.py saves only the cluster labels. To place an unseen template into an
existing cluster (hdbscan.approximate_predict), the fitted model with its prediction
data is needed. This script refits the selected setting on the same 165 template
embeddings with prediction_data=True, checks that the labels are identical to
template_clusters.csv, and saves the model to its own file. No existing output is
changed, and the model is never refitted on uploaded data.

Run:  python part_c_save_model.py      (after part_c_cluster.py)
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import json
import os

import hdbscan
import joblib
import numpy as np
import pandas as pd

from common import OUT_DIR, PART_C_REPORT, TEMPLATE_CLUSTERS_CSV, TEMPLATE_EMBEDDINGS

HDBSCAN_MODEL = os.path.join(OUT_DIR, "hdbscan_model.joblib")


def main():
    with open(PART_C_REPORT, encoding="utf-8") as f:
        selected = json.load(f)["selected"]
    assert selected["space"] == "embedding", "approximate prediction needs the embedding-space model"
    X = np.load(TEMPLATE_EMBEDDINGS)
    clusterer = hdbscan.HDBSCAN(min_cluster_size=selected["min_cluster_size"], min_samples=selected["min_samples"],
                                metric="euclidean", cluster_selection_method="eom", prediction_data=True).fit(X)

    reference = pd.read_csv(TEMPLATE_CLUSTERS_CSV).sort_values("template_id")["cluster"].to_numpy()
    if not np.array_equal(clusterer.labels_, reference):
        raise SystemExit("refit labels differ from template_clusters.csv: model not saved")
    joblib.dump(clusterer, HDBSCAN_MODEL)
    print(f"labels identical to template_clusters.csv ({clusterer.labels_.max() + 1} clusters); "
          f"saved {HDBSCAN_MODEL}")


if __name__ == "__main__":
    main()
