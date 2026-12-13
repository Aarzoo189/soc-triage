"""Part F - per-alert severity classifier.

Predicts, for every alert, a probability for each attack phase (and benign) with a
gradient-boosted tree model, then turns those probabilities into a severity score:

    severity = sum over phases of P(phase) x stage weight of that phase

where the stage weight reflects how far along the attack chain the phase is
(reconnaissance 0.25, foothold 0.6, objective 1.0). A certain scan therefore scores
0.25 and a certain exfiltration 1.0. Tiers (low/medium/high/critical) combine attack
confidence, measured against false-alarm budgets on benign alerts, with the stage of
the predicted attack (see TIERS). Training up-weights rare phases (CLASS_BOOST_ALPHA)
so they can reach the upper tiers.

Features describe each alert beyond its template: its template, cluster and ATT&CK
tactics (Parts B-D), detector signals (Wazuh rule level, detector, category), and
burst and novelty features computed per source IP, template and host from the
alerts BEFORE it in the same environment. Absolute time and the scenario name are
never features.

Evaluation is leave-one-scenario-out: each of the 8 environments is predicted by a
model trained on the other 7, so every alert gets an out-of-environment prediction.
The full model is compared with Wazuh's own rule level, a template-only model, a
model without the burst/novelty features, and logistic regression.

Run:  python part_f_severity.py      (after part_d_mitre.py)
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy import sparse
from scipy.special import expit, logsumexp, softmax

from common import (ALERT_CLUSTER_LABELS, ALERT_TEMPLATE_IDS, ALERTS_PARQUET, SEED,
                    SEVERITY_DIR, TEMPLATE_MITRE_CSV)

# How far along the attack chain each AIT-ADS phase is.
STAGE_WEIGHT = {
    "benign": 0.0,
    "network_scans": 0.25, "service_scans": 0.25, "dirb": 0.25, "wpscan": 0.25,      # reconnaissance
    "webshell": 0.6, "cracking": 0.6, "reverse_shell": 0.6,                            # foothold
    "privilege_escalation": 1.0, "service_stop": 1.0, "dnsteal": 1.0,                  # objective
}
PHASES = list(STAGE_WEIGHT)
# Tiers combine confidence and attack stage:
#   possible  = attack log-odds above the level only 5% of benign alerts reach
#   confident = attack log-odds above the level only 1% of benign alerts reach
#   stage     = expected stage weight of the predicted attack, given it is an attack
#   critical: confident and objective-stage (stage >= 0.8)
#   high:     confident and foothold-stage or later (stage >= 0.5)
#   medium:   possible
#   low:      everything else
# For each environment the two log-odds levels come from the benign alerts of the OTHER
# seven environments, so no environment sets its own thresholds.
TIERS = ["low", "medium", "high", "critical"]
FALSE_ALARM_BUDGET = {"possible": 0.05, "confident": 0.01}
STAGE_CUT = {"foothold": 0.5, "objective": 0.8}
# 0 = keep the true class mix; 1 = fully balanced classes; 0.5 = square-root compromise.
CLASS_BOOST_ALPHA = 0.5

WINDOWS = {"60s": 60, "10min": 600, "1h": 3600}
PER_CLASS_CAP = 30_000   # training rows kept per (scenario, phase); weights restore the true mix
# Regularised: with less shrinkage the trees memorise each training environment and give
# saturated 0/1 probabilities that do not transfer to an unseen environment.
HGB_PARAMS = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=500,
                  l2_regularization=1.0, early_stopping=False, random_state=SEED)

CATEGORICAL = ["template_id", "cluster", "detector", "category", "basis"]
SIGNALS = ["severity_level", "is_dedup_summary", "is_training_mode", "n_techniques", "has_srcip"]
BURST = ([f"src_count_{w}" for w in WINDOWS] + ["src_seconds_since_first", "src_is_first",
         "src_distinct_templates", "tpl_count_10min", "tpl_seconds_since_first", "tpl_is_first",
         "host_count_10min"])

FEATURES_PARQUET = os.path.join(SEVERITY_DIR, "features.parquet")
PREDICTIONS_PARQUET = os.path.join(SEVERITY_DIR, "alert_severity.parquet")
COMPARISON_CSV = os.path.join(SEVERITY_DIR, "model_comparison.csv")
PER_PHASE_CSV = os.path.join(SEVERITY_DIR, "per_phase.csv")
PER_SCENARIO_CSV = os.path.join(SEVERITY_DIR, "per_scenario.csv")
TIERS_CSV = os.path.join(SEVERITY_DIR, "tiers_by_phase.csv")
REPORT_JSON = os.path.join(SEVERITY_DIR, "part_f_report.json")


def canonical_phase(label):
    """'wpscan|dirb' -> the furthest-along component (ties: the first listed)."""
    parts = label.split("|")
    return max(parts, key=lambda p: (STAGE_WEIGHT[p], -parts.index(p)))


# ---------------------------------------------------------------- features

def window_counts(key, t, seconds):
    """For rows sorted by (key, t): alerts with the same key in [t - seconds, t], up to this row."""
    # one sortable number per row: key first, then seconds since the earliest alert (spans are weeks)
    composite = key.astype(np.float64) * 1e9 + (t - t.min())
    lo = np.searchsorted(composite, composite - seconds, side="left")
    return np.arange(len(t)) - lo + 1


def keyed_features(df, key_cols, prefix, windows):
    """Burst and novelty features for one entity (source IP, template or host)."""
    valid = df[key_cols].notna().all(axis=1).to_numpy()
    out = pd.DataFrame(index=df.index)
    if not valid.any():  # e.g. an uploaded file without host IPs: every feature of this entity is missing
        cols = [f"{prefix}_count_{name}" for name in windows] + [f"{prefix}_seconds_since_first", f"{prefix}_is_first"]
        empty = np.zeros(0, dtype=np.int64)
        return out.assign(**{c: np.nan for c in cols}), empty, empty, empty
    sub = df[valid]
    key = sub.groupby(key_cols, sort=False).ngroup().to_numpy()
    order = np.lexsort((np.arange(len(sub)), sub["t"].to_numpy(), key))
    k, t = key[order], sub["t"].to_numpy()[order]
    idx = sub.index.to_numpy()[order]
    for name, seconds in windows.items():
        out.loc[idx, f"{prefix}_count_{name}"] = window_counts(k, t, seconds)
    first = np.r_[True, k[1:] != k[:-1]]
    group_start_t = t[np.flatnonzero(first)][np.cumsum(first) - 1]
    out.loc[idx, f"{prefix}_seconds_since_first"] = t - group_start_t
    out.loc[idx, f"{prefix}_is_first"] = first.astype(float)
    return out, order, idx, k


ALERT_COLUMNS = ["scenario", "timestamp_epoch", "srcip", "host_ip", "detector_source", "component_category",
                 "severity_level", "is_dedup_summary", "is_training_mode"]
# Fixed category codes, so that new alerts are encoded exactly as the training alerts were.
# A value not in a list becomes -1, which the tree model treats as missing.
CODEBOOK = {
    "detector": ["aminer", "wazuh"],
    "category": ["ids_suricata", "log_pattern", "system_metric", "wazuh_rule"],
    "basis": ["curated", "no_adversary_behaviour", "wazuh_native"],
}


def build_features():
    """Features of every alert in the Part A table, with labels (used for training and evaluation)."""
    df = pd.read_parquet(ALERTS_PARQUET, columns=ALERT_COLUMNS + ["attack_phase"])
    template_ids = np.load(ALERT_TEMPLATE_IDS)
    clusters = np.load(ALERT_CLUSTER_LABELS)
    mitre = pd.read_csv(TEMPLATE_MITRE_CSV, keep_default_na=False).set_index("template_id")
    return compute_features(df, template_ids, clusters, mitre)


def compute_features(df, template_ids, clusters, mitre, tactics=None):
    """Features for alerts in the Part A schema.

    template_ids / clusters: one per alert (-1 = template not seen in training).
    tactics: the tactic list the model was trained with; None = take it from `mitre`.
    """
    df = df.copy()
    df["template_id"] = template_ids
    # unclustered (-1) -> 0: tree categories must be >= 0; an unseen template stays missing (-1)
    df["cluster"] = np.where(np.asarray(template_ids) >= 0, np.asarray(clusters) + 1, -1)
    df = df.rename(columns={"timestamp_epoch": "t", "detector_source": "detector",
                            "component_category": "category"})
    assert df["t"].notna().all(), "every alert needs a timestamp for the burst features"

    if tactics is None:
        tactics = sorted({t for s in mitre["tactics"] if s for t in s.split("|")})
    for tac in tactics:
        col = "tactic_" + tac.lower().replace(" ", "_")
        df[col] = df["template_id"].map(mitre["tactics"].str.split("|").map(lambda l, tac=tac: tac in l)).astype(float)
    df["n_techniques"] = df["template_id"].map(mitre["technique_ids"].map(lambda s: len(s.split("|")) if s else 0))
    df["basis"] = df["template_id"].map(mitre["basis"])
    df["has_srcip"] = df["srcip"].notna().astype(float)
    df["is_dedup_summary"] = df["is_dedup_summary"].astype(float)
    df["is_training_mode"] = df["is_training_mode"].astype(float)

    src, order, idx, k = keyed_features(df, ["scenario", "srcip"], "src", WINDOWS)
    # distinct templates this source has triggered so far (in time order)
    tpl_sorted = df.loc[idx, "template_id"].to_numpy()
    pair_first = ~pd.DataFrame({"k": k, "tpl": tpl_sorted}).duplicated().to_numpy()
    distinct = pd.Series(pair_first.astype(int)).groupby(k).cumsum().to_numpy()
    src.loc[idx, "src_distinct_templates"] = distinct
    tpl, *_ = keyed_features(df, ["scenario", "template_id"], "tpl", {"10min": 600})
    host, *_ = keyed_features(df, ["scenario", "host_ip"], "host", {"10min": 600})
    host = host[["host_count_10min"]]
    df = pd.concat([df, src, tpl, host], axis=1)

    labelled = "attack_phase" in df.columns
    if labelled:
        df["phase"] = df["attack_phase"].map(canonical_phase)
        df["is_attack"] = (df["phase"] != "benign").astype(int)
    for c, values in CODEBOOK.items():
        df[c] = pd.Categorical(df[c], categories=values).codes
    tactic_cols = ["tactic_" + tac.lower().replace(" ", "_") for tac in tactics]
    keep = (["scenario"] + (["attack_phase", "phase", "is_attack"] if labelled else [])
            + CATEGORICAL + SIGNALS + tactic_cols + BURST)
    feats = df[keep].copy()
    float_cols = SIGNALS + tactic_cols + BURST
    feats[float_cols] = feats[float_cols].astype(np.float32)
    feats["template_id"] = feats["template_id"].astype(np.int32)
    return feats, tactic_cols


# ---------------------------------------------------------------- models

def training_sample(train, rng):
    """Cap rows per (scenario, phase). Sample weights first restore the original class
    mix, then boost each phase by (benign alerts / phase alerts) ** CLASS_BOOST_ALPHA,
    so rare phases get probabilities large enough to reach the upper tiers."""
    totals = train["phase"].value_counts()
    boost = (totals["benign"] / totals) ** CLASS_BOOST_ALPHA
    parts, weights = [], []
    for (_, phase), g in train.groupby(["scenario", "phase"], sort=False):
        n = min(len(g), PER_CLASS_CAP)
        take = g.sample(n=n, random_state=rng) if n < len(g) else g
        parts.append(take)
        weights.append(np.full(n, len(g) / n * boost[phase]))
    return pd.concat(parts), np.concatenate(weights)


def fit_hgb(train, weights, columns):
    cat = [c in CATEGORICAL for c in columns]
    model = HistGradientBoostingClassifier(categorical_features=cat, **HGB_PARAMS)
    return model.fit(train[columns].to_numpy(np.float32), train["phase"].to_numpy(), sample_weight=weights)


def phase_scores(model, test, columns):
    """Phase probabilities, plus the attack-vs-benign log-odds used for ranking.

    The log-odds come from the raw class scores in float64: probabilities near 0 or 1
    lose their ordering when computed as 1 - P(benign), let alone stored as float32.
    """
    raw = model.decision_function(test[columns].to_numpy(np.float32)).astype(np.float64)
    proba = softmax(raw, axis=1)
    out = np.zeros((len(test), len(PHASES)), dtype=np.float32)
    for j, cls in enumerate(model.classes_):
        out[:, PHASES.index(cls)] = proba[:, j]
    b = list(model.classes_).index("benign")
    attack = [j for j in range(raw.shape[1]) if j != b]
    return out, logsumexp(raw[:, attack], axis=1) - raw[:, b]


def lr_design(df, numeric, encoder=None, scaler=None):
    x_num = df[numeric].fillna(-1).to_numpy(np.float64)
    x_num = np.sign(x_num) * np.log1p(np.abs(x_num))
    if encoder is None:
        encoder = OneHotEncoder(handle_unknown="ignore").fit(df[["template_id", "detector", "category"]])
        scaler = StandardScaler().fit(x_num)
    x = sparse.hstack([encoder.transform(df[["template_id", "detector", "category"]]),
                       sparse.csr_matrix(scaler.transform(x_num))]).tocsr()
    return x, encoder, scaler


# ---------------------------------------------------------------- evaluation

def detection_metrics(y, score, threshold=0.5):
    """threshold = the attack/benign boundary on this score's scale (0 for log-odds)."""
    pred = score >= threshold
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    return {"roc_auc": float(roc_auc_score(y, score)), "pr_auc": float(average_precision_score(y, score)),
            "precision_at_boundary": tp / max(tp + fp, 1), "recall_at_boundary": tp / max(int(y.sum()), 1)}


def per_phase_auc(phase, score):
    """How well the score ranks each attack phase's alerts above benign alerts."""
    benign = phase == "benign"
    out = {}
    for p in PHASES[1:]:
        m = phase == p
        if m.sum():
            sel = benign | m
            out[p] = float(roc_auc_score(m[sel], score[sel]))
    return out


def assign_tiers(logit, probs, scenario, phase, weights_vec):
    """Tier per alert (see TIERS); cut-offs for each environment from the other seven."""
    attack_p = probs[:, 1:].sum(axis=1)
    stage = (probs[:, 1:] @ weights_vec[1:]) / np.maximum(attack_p, 1e-12)
    tiers = np.full(len(logit), "low", dtype=object)
    cutoffs = {}
    for s in np.unique(scenario):
        here = scenario == s
        others_benign = logit[(~here) & (phase == "benign")]
        cut = {k: float(np.quantile(others_benign, 1 - b)) for k, b in FALSE_ALARM_BUDGET.items()}
        cutoffs[s] = cut
        possible, confident = here & (logit >= cut["possible"]), here & (logit >= cut["confident"])
        tiers[possible] = "medium"
        # an earlier rule also let possible + objective-stage alerts into high; that put 4x as many
        # benign alerts in high/critical (27,683 vs 6,992) for 1.6x as many rare attacks
        tiers[confident & (stage >= STAGE_CUT["foothold"])] = "high"
        tiers[confident & (stage >= STAGE_CUT["objective"])] = "critical"
    return tiers, stage, cutoffs


def main():
    t0 = time.time()
    os.makedirs(SEVERITY_DIR, exist_ok=True)
    feats, tactic_cols = build_features()
    feats.to_parquet(FEATURES_PARQUET, index=False)
    print(f"features: {len(feats):,} alerts x {len(CATEGORICAL + SIGNALS + tactic_cols + BURST)} "
          f"({time.time() - t0:.0f}s)")

    variants = {
        "template only": ["template_id"],
        "template + signals + tactics (no burst/novelty)": CATEGORICAL + SIGNALS + tactic_cols,
        "full model": CATEGORICAL + SIGNALS + tactic_cols + BURST,
    }
    lr_numeric = SIGNALS + tactic_cols + BURST
    weights_vec = np.array([STAGE_WEIGHT[p] for p in PHASES], dtype=np.float32)

    phase = feats["phase"].to_numpy()
    y = feats["is_attack"].to_numpy()
    oof = {name: np.zeros((len(feats), len(PHASES)), dtype=np.float32) for name in variants}
    oof_logit = {name: np.zeros(len(feats)) for name in variants}
    oof_lr = np.zeros(len(feats))
    rng = np.random.RandomState(SEED)
    scenarios = sorted(feats["scenario"].unique())
    for i, held_out in enumerate(scenarios, 1):
        test_mask = (feats["scenario"] == held_out).to_numpy()
        train, w = training_sample(feats[~test_mask], rng)
        test = feats[test_mask]
        for name, columns in variants.items():
            model = fit_hgb(train, w, columns)
            oof[name][test_mask], oof_logit[name][test_mask] = phase_scores(model, test, columns)
        x_tr, enc, sc = lr_design(train, lr_numeric)
        lr = LogisticRegression(max_iter=300, C=1.0).fit(x_tr, train["is_attack"], sample_weight=w)
        oof_lr[test_mask] = lr.decision_function(lr_design(test, lr_numeric, enc, sc)[0])
        print(f"[{i}/{len(scenarios)}] held out {held_out}: trained on {len(train):,} sampled rows "
              f"({time.time() - t0:.0f}s)")

    # ---- comparison of all scorers on the out-of-environment predictions
    wazuh_level = (feats["severity_level"].fillna(0) / 15).to_numpy()
    # (score, attack/benign boundary on that score's scale)
    scores = {"Wazuh rule level (baseline)": (wazuh_level, 0.5),
              "logistic regression (all features)": (oof_lr, 0.0)}
    for name in variants:
        scores[name] = (oof_logit[name], 0.0)
    rows, phase_rows = [], []
    for name, (s, threshold) in scores.items():
        rows.append({"model": name, **detection_metrics(y, s, threshold)})
        phase_rows.append({"model": name, **per_phase_auc(phase, s)})
    comparison = pd.DataFrame(rows)
    per_phase = pd.DataFrame(phase_rows).set_index("model").T
    per_phase.insert(0, "alerts", [int((phase == p).sum()) for p in per_phase.index])
    comparison.to_csv(COMPARISON_CSV, index=False)
    per_phase.to_csv(PER_PHASE_CSV)

    # ---- the full model's severity output
    probs = oof["full model"]
    logit = oof_logit["full model"]
    severity = probs @ weights_vec
    tiers, attack_stage, cutoffs = assign_tiers(logit, probs, feats["scenario"].to_numpy(), phase, weights_vec)
    pred_phase = np.array(PHASES)[probs.argmax(axis=1)]
    per_scenario = pd.DataFrame([
        {"scenario": s, "alerts": int(m.sum()), "attack_share": float(y[m].mean()),
         **{k: v for k, v in detection_metrics(y[m], logit[m], 0.0).items() if k in ("roc_auc", "pr_auc")}}
        for s in scenarios for m in [(feats["scenario"] == s).to_numpy()]])
    per_scenario.to_csv(PER_SCENARIO_CSV, index=False)

    tier_table = pd.crosstab(pd.Series(phase, name="true_phase"), pd.Series(tiers, name="tier"))
    tier_table = tier_table.reindex(columns=TIERS, fill_value=0).reindex(PHASES)
    tier_table["medium_or_above"] = (tier_table[TIERS[1:]].sum(axis=1) / tier_table[TIERS].sum(axis=1)).round(4)
    tier_table["high_or_critical"] = (tier_table[["high", "critical"]].sum(axis=1) / tier_table[TIERS].sum(axis=1)).round(4)
    tier_table.to_csv(TIERS_CSV)

    alerts = pd.read_parquet(ALERTS_PARQUET, columns=["alert_uid"])
    out = pd.DataFrame({"alert_uid": alerts["alert_uid"], "scenario": feats["scenario"],
                        "p_attack": expit(logit), "attack_log_odds": logit, "predicted_phase": pred_phase,
                        "severity": severity, "attack_stage": attack_stage, "tier": tiers})
    for j, p in enumerate(PHASES):
        out[f"p_{p}"] = probs[:, j]
    out.to_parquet(PREDICTIONS_PARQUET, index=False)

    high = np.isin(tiers, ["high", "critical"])
    stage = np.array([STAGE_WEIGHT[p] for p in phase])
    report = {
        "alerts": int(len(feats)), "scenarios": scenarios, "phases": PHASES, "stage_weight": STAGE_WEIGHT,
        "tiers": TIERS, "false_alarm_budget": FALSE_ALARM_BUDGET, "stage_cut": STAGE_CUT,
        "log_odds_cutoffs_per_scenario": cutoffs, "class_boost_alpha": CLASS_BOOST_ALPHA,
        "hgb_params": HGB_PARAMS, "per_class_cap": PER_CLASS_CAP,
        "comparison": comparison.to_dict(orient="records"),
        "tier_counts": pd.Series(tiers).value_counts().to_dict(),
        "high_or_critical_share": {
            "benign": float(high[phase == "benign"].mean()),
            "reconnaissance": float(high[stage == 0.25].mean()),
            "foothold": float(high[stage == 0.6].mean()),
            "objective": float(high[stage == 1.0].mean()),
        },
    }
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=float)

    pd.set_option("display.width", 220)
    print("\nattack detection, out-of-environment (all 8 scenarios pooled):")
    print(comparison.round(3).to_string(index=False))
    print("\nper-phase ROC-AUC against benign:")
    print(per_phase.round(3).to_string())
    print("\nseverity tiers by true phase (full model):")
    print(tier_table.to_string())
    print("\nshare placed in high or critical:", {k: round(v, 3) for k, v in report["high_or_critical_share"].items()})
    print(f"\nsaved to {SEVERITY_DIR} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
