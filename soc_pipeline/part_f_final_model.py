"""Part F - train and save the final severity model for scoring new alerts.

part_f_severity.py evaluates the classifier leave-one-environment-out: its 8 models
each score one unseen environment and are then discarded, so all reported figures
come from that script. This script trains ONE model on all 8 environments with the
same features, settings and class weighting, and saves it with everything needed to
score new alerts (score_new_alerts.py):

  * the model and its feature columns and tactic list,
  * the phase list, stage weights and tier rules,
  * the tier thresholds (attack log-odds reached by only 5% / 1% of benign alerts),
    taken from the out-of-environment scores in alert_severity.parquet: the final
    model's scores on its own training alerts would be optimistic.

Run:  python part_f_final_model.py      (after part_f_severity.py)
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import json
import os
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from common import SEED, SEVERITY_DIR, TEMPLATE_MITRE_CSV
from part_f_severity import (BURST, CATEGORICAL, CLASS_BOOST_ALPHA, CODEBOOK, FALSE_ALARM_BUDGET,
                             HGB_PARAMS, PER_CLASS_CAP, PHASES, PREDICTIONS_PARQUET, SIGNALS, STAGE_CUT,
                             STAGE_WEIGHT, build_features, fit_hgb, training_sample)

MODEL_PATH = os.path.join(SEVERITY_DIR, "final_model.joblib")
MODEL_CARD = os.path.join(SEVERITY_DIR, "final_model_card.json")


def main():
    t0 = time.time()
    feats, tactic_cols = build_features()
    columns = CATEGORICAL + SIGNALS + tactic_cols + BURST
    mitre = pd.read_csv(TEMPLATE_MITRE_CSV, keep_default_na=False)
    tactics = sorted({t for s in mitre["tactics"] if s for t in s.split("|")})  # as compute_features does
    assert ["tactic_" + t.lower().replace(" ", "_") for t in tactics] == tactic_cols
    train, weights = training_sample(feats, np.random.RandomState(SEED))
    model = fit_hgb(train, weights, columns)
    print(f"trained on {len(train):,} sampled alerts from all {feats['scenario'].nunique()} environments "
          f"({time.time() - t0:.0f}s)")

    oof = pd.read_parquet(PREDICTIONS_PARQUET, columns=["attack_log_odds"])["attack_log_odds"].to_numpy()
    benign = (feats["phase"] == "benign").to_numpy()
    thresholds = {k: float(np.quantile(oof[benign], 1 - b)) for k, b in FALSE_ALARM_BUDGET.items()}

    bundle = {
        "model": model, "columns": columns, "tactics": tactics, "tactic_cols": tactic_cols, "codebook": CODEBOOK,
        "phases": PHASES, "stage_weight": STAGE_WEIGHT, "stage_cut": STAGE_CUT,
        "false_alarm_budget": FALSE_ALARM_BUDGET, "log_odds_thresholds": thresholds,
    }
    joblib.dump(bundle, MODEL_PATH)

    card = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trained_on": sorted(feats["scenario"].unique()), "training_rows": int(len(train)),
        "alerts_available": int(len(feats)), "classes": [str(c) for c in model.classes_],
        "features": columns, "hgb_params": HGB_PARAMS, "per_class_cap": PER_CLASS_CAP,
        "class_boost_alpha": CLASS_BOOST_ALPHA, "log_odds_thresholds": thresholds,
        "threshold_source": "out-of-environment benign scores from part_f_severity.py",
        "evaluation": "see part_f_report.json; this model has no held-out test set of its own",
    }
    with open(MODEL_CARD, "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2)
    print(f"tier thresholds (attack log-odds): {thresholds}")
    print(f"saved {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1e6:.1f} MB) and {MODEL_CARD} "
          f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
