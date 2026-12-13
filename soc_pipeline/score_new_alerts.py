"""Score new alerts with the saved final severity model.

Input: a parquet file of alerts in the Part A schema (for example the output of
part_a_prepare.py run on new raw files). Each alert is matched to a known template
by its embedding text and Suricata signature (Part B rules), takes that template's
cluster and ATT&CK mapping, gets the same burst and novelty features as in training,
and is scored and tiered exactly as in part_f_severity.py.

Alerts whose template was never seen in training are still scored, with the template,
cluster and ATT&CK features left missing; they are counted in the summary.

Run:  python score_new_alerts.py <alerts.parquet> [output.parquet]
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp, softmax

from common import SEVERITY_DIR, TEMPLATE_CLUSTERS_CSV, TEMPLATE_MITRE_CSV
from part_b_embed import build_semantic_text
from part_f_severity import ALERT_COLUMNS, compute_features

MODEL_PATH_V1 = os.path.join(SEVERITY_DIR, "final_model.joblib")
MODEL_PATH_V2 = os.path.join(SEVERITY_DIR, "final_model_v2.joblib")
# The v2 model (50 features, refined labels; part_f_final_model_v2.py) is used when it exists.
# Set SOC_SEVERITY_MODEL=v1 to fall back to the original 28-feature model.
MODEL_PATH = (MODEL_PATH_V1 if os.environ.get("SOC_SEVERITY_MODEL", "").lower() == "v1"
              or not os.path.exists(MODEL_PATH_V2) else MODEL_PATH_V2)
V2_INPUT_COLUMNS = ["raw_text", "wazuh_groups"]  # extra alert columns the v2 features read


def model_features(alerts, ids, clusters, mitre, bundle):
    """Model input for alerts in the Part A schema: v1 features, plus the v2 raw-log and
    sequence features when the bundle needs them (alerts then also need raw_text, wazuh_groups)."""
    feats, _ = compute_features(alerts[ALERT_COLUMNS], ids, clusters, mitre, tactics=bundle["tactics"])
    if bundle.get("needs_v2_features"):
        from part_f_features_v2 import v2_features
        v2 = v2_features(alerts.reset_index(drop=True), ids)
        feats = pd.concat([feats.reset_index(drop=True), v2], axis=1)
    return feats


def match_templates(alerts):
    """Template id per alert (-1 = unseen), using the Part B template key."""
    text = build_semantic_text(alerts)
    is_suricata = (alerts["component_category"] == "ids_suricata") & alerts["rule_signature_id"].notna()
    signature = alerts["rule_signature_id"].where(is_suricata, "").fillna("")
    known = pd.read_csv(TEMPLATE_CLUSTERS_CSV, keep_default_na=False)
    lookup = {(t, s): i for t, s, i in zip(known["semantic_text"], known["signature"], known["template_id"])}
    ids = np.array([lookup.get(k, -1) for k in zip(text, signature)], dtype=np.int64)
    clusters = known.set_index("template_id")["cluster"].reindex(ids).fillna(-1).to_numpy(dtype=np.int64)
    return ids, clusters


def score(alerts, bundle):
    ids, clusters = match_templates(alerts)
    mitre = pd.read_csv(TEMPLATE_MITRE_CSV, keep_default_na=False).set_index("template_id")
    feats = model_features(alerts, ids, clusters, mitre, bundle)
    out = predict(feats, bundle)
    out.insert(0, "alert_uid", alerts["alert_uid"].to_numpy())
    out.insert(1, "scenario", alerts["scenario"].to_numpy())
    out.insert(2, "template_id", ids)
    out.insert(3, "known_template", ids >= 0)
    return out


def predict(feats, bundle):
    """Attack probability, phase probabilities, severity and tier from computed features."""
    model, phases = bundle["model"], bundle["phases"]
    raw = model.decision_function(feats[bundle["columns"]].to_numpy(np.float32)).astype(np.float64)
    proba = softmax(raw, axis=1)
    probs = np.zeros((len(feats), len(phases)))
    for j, cls in enumerate(model.classes_):
        probs[:, phases.index(cls)] = proba[:, j]
    b = list(model.classes_).index("benign")
    logit = logsumexp(np.delete(raw, b, axis=1), axis=1) - raw[:, b]

    weights = np.array([bundle["stage_weight"][p] for p in phases])
    attack_p = probs[:, 1:].sum(axis=1)
    stage = (probs[:, 1:] @ weights[1:]) / np.maximum(attack_p, 1e-12)
    cut, stage_cut = bundle["log_odds_thresholds"], bundle["stage_cut"]
    tier = np.full(len(feats), "low", dtype=object)
    possible, confident = logit >= cut["possible"], logit >= cut["confident"]
    tier[possible] = "medium"
    tier[confident & (stage >= stage_cut["foothold"])] = "high"
    tier[confident & (stage >= stage_cut["objective"])] = "critical"

    out = pd.DataFrame({
        "p_attack": expit(logit), "attack_log_odds": logit,
        "predicted_phase": np.array(phases)[probs.argmax(axis=1)],
        "severity": probs @ weights, "attack_stage": stage, "tier": tier,
    })
    if bundle.get("calibrator") is not None:
        out["p_attack_calibrated"] = bundle["calibrator"].predict(logit)
    for j, p in enumerate(phases):
        out[f"p_{p}"] = probs[:, j]
    return out


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python score_new_alerts.py <alerts.parquet> [output.parquet]")
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(src)[0] + "_scored.parquet"
    t0 = time.time()
    bundle = joblib.load(MODEL_PATH)
    cols = ALERT_COLUMNS + ["alert_uid", "title", "wazuh_groups", "mitre_technique", "mitre_tactic",
                            "rule_signature_id"] + (["raw_text"] if bundle.get("needs_v2_features") else [])
    alerts = pd.read_parquet(src, columns=cols)
    out = score(alerts, bundle)
    out.to_parquet(dst, index=False)

    print(f"scored {len(out):,} alerts in {time.time() - t0:.0f}s -> {dst}")
    print(f"alerts with an unseen template: {(~out['known_template']).sum():,}")
    print("tiers:", out["tier"].value_counts().reindex(["critical", "high", "medium", "low"], fill_value=0).to_dict())


if __name__ == "__main__":
    main()
