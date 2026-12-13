"""Part F v2 - train and save the final severity model used by the dashboard and Upload & Analyze.

The model is the best configuration of the research runs: "v2 full" (50 features: v1 + dns, web,
auth, seq) trained on the refined labels of part_a_label_refinement.py. Its reported figures come
from the leave-one-environment-out run in soc_outputs/severity/run_v2_refined/ (part_f_severity_v2.py
--labels=refined, then evaluate_severity.py); this script trains ONE model on all 8 environments
with the same features, sample and settings and saves it for scoring new alerts.

  * tier thresholds: attack log-odds reached by only 5% / 1% of benign alerts, taken from the
    out-of-environment scores in run_v2_refined/alert_severity.parquet (the final model's scores on
    its own training alerts would be optimistic),
  * an isotonic calibrator for P(attack), fitted on the same out-of-environment scores.

The v1 model (final_model.joblib) is left unchanged as a fallback.

Run:  python part_f_final_model_v2.py      (after part_f_severity_v2.py --labels=refined)
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import json
import os
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from common import SEED, SEVERITY_DIR, TEMPLATE_MITRE_CSV
from part_f_features_v2 import GROUPS
from part_f_severity import (BURST, CATEGORICAL, CLASS_BOOST_ALPHA, CODEBOOK, FALSE_ALARM_BUDGET, HGB_PARAMS,
                             PER_CLASS_CAP, PHASES, SIGNALS, STAGE_CUT, STAGE_WEIGHT, training_sample)
from part_f_severity_v2 import fit

RUN_DIR = os.path.join(SEVERITY_DIR, "run_v2_refined")
MODEL_PATH_V2 = os.path.join(SEVERITY_DIR, "final_model_v2.joblib")
MODEL_CARD_V2 = os.path.join(SEVERITY_DIR, "final_model_v2_card.json")


def main():
    t0 = time.time()
    feats = pd.read_parquet(os.path.join(RUN_DIR, "features.parquet"))  # refined labels in "phase"
    tactic_cols = [c for c in feats.columns if c.startswith("tactic_")]
    columns = CATEGORICAL + SIGNALS + tactic_cols + BURST + [c for g in GROUPS.values() for c in g]
    mitre = pd.read_csv(TEMPLATE_MITRE_CSV, keep_default_na=False)
    tactics = sorted({t for s in mitre["tactics"] if s for t in s.split("|")})
    assert ["tactic_" + t.lower().replace(" ", "_") for t in tactics] == tactic_cols
    assert len(columns) == 50, len(columns)  # as in run_v2_refined/report.json

    train, weights = training_sample(feats, np.random.RandomState(SEED))
    model = fit(train, weights, columns)
    print(f"trained on {len(train):,} sampled alerts from all {feats['scenario'].nunique()} environments "
          f"({time.time() - t0:.0f}s)", flush=True)

    oof = pd.read_parquet(os.path.join(RUN_DIR, "alert_severity.parquet"), columns=["attack_log_odds"])
    oof = oof["attack_log_odds"].to_numpy()
    benign = (feats["phase"] == "benign").to_numpy()
    thresholds = {k: float(np.quantile(oof[benign], 1 - b)) for k, b in FALSE_ALARM_BUDGET.items()}
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, (~benign).astype(float))

    bundle = {
        "version": "v2-refined", "model": model, "columns": columns, "tactics": tactics, "tactic_cols": tactic_cols,
        "codebook": CODEBOOK, "phases": PHASES, "stage_weight": STAGE_WEIGHT, "stage_cut": STAGE_CUT,
        "false_alarm_budget": FALSE_ALARM_BUDGET, "log_odds_thresholds": thresholds,
        "needs_v2_features": True, "calibrator": calibrator,
    }
    joblib.dump(bundle, MODEL_PATH_V2)

    card = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "version": "v2-refined",
        "labels": "refined (part_a_label_refinement.py, 5x enrichment rule)",
        "trained_on": sorted(feats["scenario"].unique()), "training_rows": int(len(train)),
        "alerts_available": int(len(feats)), "classes": [str(c) for c in model.classes_],
        "n_features": len(columns), "features": columns, "hgb_params": HGB_PARAMS,
        "per_class_cap": PER_CLASS_CAP, "class_boost_alpha": CLASS_BOOST_ALPHA,
        "log_odds_thresholds": thresholds,
        "threshold_source": "out-of-environment benign scores, run_v2_refined/alert_severity.parquet",
        "calibration": "isotonic on the same out-of-environment scores",
        "evaluation": "see run_v2_refined/evaluation*/summary.json; this model has no held-out test set of its own",
    }
    with open(MODEL_CARD_V2, "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2)
    print(f"tier thresholds (attack log-odds): {thresholds}")
    print(f"saved {MODEL_PATH_V2} ({os.path.getsize(MODEL_PATH_V2) / 1e6:.1f} MB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
