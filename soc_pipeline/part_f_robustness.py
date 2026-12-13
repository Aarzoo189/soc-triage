"""Part F robustness runs for the paper (same leave-one-environment-out protocol as part_f_severity_v2.py).

  ablations   v2 variants trained and scored on one label set, on the SAME training sample per
              fold as the "v2 full" run (the random sequence is identical), so differences are paired:
                refined labels : without template ID
                                 without template ID, cluster ID and mapping basis
                                 without run-clock features
                                 without run-clock features (extended)
                original labels: without run-clock features, without run-clock features (extended)
              run-clock features           = time since the source / template was first seen and the
                                             AMiner training-mode flag
              run-clock features (extended) = those plus the first-occurrence flags (source, template,
                                             user) and the running count of distinct templates per source

  nested      strict nested thresholds for the primary model (v2 trained on refined labels): for each
              test environment the tier cut-offs and the isotonic calibration are fitted on scores from
              inner models that never saw the test environment (7 inner folds of 6 environments each),
              and compared with the cross-fitted cut-offs used in the paper.

Every finished fold is saved, so an interrupted run resumes.
Writes soc_outputs/severity/robustness/ (ablations_<labels>.csv, nested.json, checkpoints).

Run:  python part_f_robustness.py ablations refined | ablations original | nested
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, f1_score

import evaluate_severity as ev
from common import SEED, SEVERITY_DIR
from part_f_features_v2 import GROUPS
from part_f_severity import (BURST, CATEGORICAL, FALSE_ALARM_BUDGET, PHASES, SIGNALS, STAGE_CUT, STAGE_WEIGHT,
                             assign_tiers, training_sample)
from part_f_severity_v2 import SCANS, build_v2, fit, log_probs, scores, use_refined_labels

OUT = os.path.join(SEVERITY_DIR, "robustness")
BASE_RUN = {"original": "run_v2", "refined": "run_v2_refined"}
CLOCK = ["src_seconds_since_first", "tpl_seconds_since_first", "is_training_mode"]
CLOCK_EXT = CLOCK + ["src_is_first", "tpl_is_first", "user_is_first", "src_distinct_templates"]


def variants_for(labels, v2_all):
    drop = lambda cols: [c for c in v2_all if c not in cols]
    v = {}
    if labels == "refined":
        v["v2 without template ID"] = drop(["template_id"])
        v["v2 without template ID, cluster ID and mapping basis"] = drop(["template_id", "cluster", "basis"])
    v["v2 without run-clock features"] = drop(CLOCK)
    v["v2 without run-clock features (extended)"] = drop(CLOCK_EXT)
    return v


def load_feats(labels, t0):
    feats, tactic_cols = build_v2(t0)
    if labels == "refined":
        feats = use_refined_labels(feats)
    v2_all = CATEGORICAL + SIGNALS + tactic_cols + BURST + [c for g in GROUPS.values() for c in g]
    assert len(v2_all) == 50
    return feats, v2_all


def metrics(name, d, probs, logit, weights_vec):
    """Headline figures of one variant; d is evaluate_severity.load() of the base run (labels already set)."""
    env, phase = d["env"].to_numpy(), d["phase"].to_numpy()
    tiers, stage, _ = assign_tiers(logit, probs, env, phase, weights_vec)
    d = d.copy()
    d["tier"], d["logit"], d["severity"] = tiers, logit, probs @ weights_vec
    d["pred_phase"] = np.array(PHASES)[probs.argmax(axis=1)]
    hc = np.isin(tiers, ["high", "critical"])
    late = d["late"].to_numpy()
    rest = ~np.isin(phase, SCANS)
    row = {"variant": name,
           "pr_auc_without_scans": average_precision_score(d["attack"].to_numpy()[rest], logit[rest]),
           "macro_f1": f1_score(phase, d["pred_phase"], labels=PHASES, average="macro", zero_division=0),
           "high_critical": int(hc.sum()), "hc_precision_late": float(late[hc].mean()) if hc.any() else np.nan,
           "hc_recall_late": float((hc & late).sum() / late.sum())}
    inc = ev.incidents(d)
    row["incident_precision_late"], row["incident_recall_late"] = inc["flagged_precision_late"], inc["late_incident_recall"]
    k = int(hc.sum())
    prior = ev.template_prior(d)
    rng = np.random.RandomState(SEED)
    order = np.lexsort([rng.random(len(d)), -prior])
    row["late_in_top_k_model"] = int((hc & late).sum())
    row["late_in_top_k_template_prior"] = int(late[order[:k]].sum())
    benign = phase == "benign"
    for p in PHASES[1:]:
        if p in SCANS:
            continue
        sel = benign | (phase == p)
        row[f"pr_auc_{p}"] = average_precision_score(phase[sel] == p, logit[sel]) if (phase == p).any() else np.nan
    return row


def ablations(labels):
    t0 = time.time()
    feats, v2_all = load_feats(labels, t0)
    variants = variants_for(labels, v2_all)
    weights_vec = np.array([STAGE_WEIGHT[p] for p in PHASES], dtype=np.float32)
    n = len(feats)
    oof = {name: np.zeros((n, len(PHASES)), dtype=np.float32) for name in variants}
    rng = np.random.RandomState(SEED)   # same sequence as part_f_severity_v2.py: same training sample per fold
    envs = sorted(feats["scenario"].unique())
    ckpt_dir = os.path.join(OUT, f"checkpoints_{labels}")
    os.makedirs(ckpt_dir, exist_ok=True)
    for i, held_out in enumerate(envs, 1):
        test_mask = (feats["scenario"] == held_out).to_numpy()
        train, w = training_sample(feats[~test_mask], rng)
        ckpt = os.path.join(ckpt_dir, f"fold_{held_out}.npz")
        if os.path.exists(ckpt):
            saved = np.load(ckpt)
            if all(f"v{j}" in saved for j in range(len(variants))):
                for j, name in enumerate(variants):
                    oof[name][test_mask] = saved[f"v{j}"]
                print(f"[{i}/{len(envs)}] {held_out}: loaded from checkpoint", flush=True)
                continue
        test = feats[test_mask]
        for name, cols in variants.items():
            oof[name][test_mask] = log_probs(fit(train, w, cols), test, cols)
        np.savez(ckpt, **{f"v{j}": oof[name][test_mask] for j, name in enumerate(variants)})
        print(f"[{i}/{len(envs)}] {held_out}: {len(variants)} variants ({time.time() - t0:.0f}s)", flush=True)
    del feats

    base_dir = os.path.join(SEVERITY_DIR, BASE_RUN[labels])
    d = ev.load(base_dir, labels)
    pred = pd.read_parquet(os.path.join(base_dir, "alert_severity.parquet"),
                           columns=["attack_log_odds"] + [f"p_{p}" for p in PHASES])
    rows = [metrics("v2 full (all 50 features)", d, pred[[f"p_{p}" for p in PHASES]].to_numpy(np.float32),
                    pred["attack_log_odds"].to_numpy(), weights_vec)]
    for name, lp in oof.items():
        probs, logit = scores(lp.astype(np.float64))
        rows.append(metrics(name, d, probs, logit, weights_vec))
    table = pd.DataFrame(rows)
    table.insert(1, "labels", labels)
    path = os.path.join(OUT, f"ablations_{labels}.csv")
    table.to_csv(path, index=False)
    pd.set_option("display.width", 250)
    print(table.round(4).T.to_string())
    print(f"saved {path} ({time.time() - t0:.0f}s)")


def nested():
    """Strict nested cut-offs and calibration for the primary model (v2, refined labels)."""
    t0 = time.time()
    feats, v2_all = load_feats("refined", t0)
    envs = sorted(feats["scenario"].unique())
    env = feats["scenario"].to_numpy()
    benign = (feats["phase"] == "benign").to_numpy()
    y = feats["is_attack"].to_numpy()
    ckpt_dir = os.path.join(OUT, "checkpoints_nested")
    os.makedirs(ckpt_dir, exist_ok=True)
    rng = np.random.RandomState(SEED + 1)
    inner = {}   # (outer, inner env) -> logits of the inner env from a model that saw neither
    for e in envs:
        for j in envs:
            if j == e:
                continue
            mask_train = (env != e) & (env != j)
            train, w = training_sample(feats[mask_train], rng)   # drawn even when cached: keeps the sequence fixed
            ckpt = os.path.join(ckpt_dir, f"outer_{e}_inner_{j}.npy")
            if os.path.exists(ckpt):
                inner[(e, j)] = np.load(ckpt)
                continue
            lp = log_probs(fit(train, w, v2_all), feats[env == j], v2_all)
            inner[(e, j)] = scores(lp)[1].astype(np.float64)
            np.save(ckpt, inner[(e, j)])
            print(f"outer {e}, inner {j} done ({time.time() - t0:.0f}s)", flush=True)
    del feats

    base_dir = os.path.join(SEVERITY_DIR, BASE_RUN["refined"])
    d = ev.load(base_dir, "refined")
    pred = pd.read_parquet(os.path.join(base_dir, "alert_severity.parquet"))
    logit = pred["attack_log_odds"].to_numpy()
    probs = pred[[f"p_{p}" for p in PHASES]].to_numpy()
    weights_vec = np.array([STAGE_WEIGHT[p] for p in PHASES])
    attack_p = probs[:, 1:].sum(axis=1)
    stage = (probs[:, 1:] @ weights_vec[1:]) / np.maximum(attack_p, 1e-12)
    late = d["late"].to_numpy()

    tiers_nested = np.full(len(d), "low", dtype=object)
    p_cal_nested = np.zeros(len(d))
    cuts = {}
    for e in envs:
        here = env == e
        others = [j for j in envs if j != e]
        in_logit = np.concatenate([inner[(e, j)] for j in others])
        in_benign = np.concatenate([benign[env == j] for j in others])
        in_y = np.concatenate([y[env == j] for j in others])
        cut = {k: float(np.quantile(in_logit[in_benign], 1 - b)) for k, b in FALSE_ALARM_BUDGET.items()}
        cross = {k: float(np.quantile(logit[(~here) & benign], 1 - b)) for k, b in FALSE_ALARM_BUDGET.items()}
        cuts[e] = {"nested": cut, "cross_fitted": cross}
        possible, confident = here & (logit >= cut["possible"]), here & (logit >= cut["confident"])
        tiers_nested[possible] = "medium"
        tiers_nested[confident & (stage >= STAGE_CUT["foothold"])] = "high"
        tiers_nested[confident & (stage >= STAGE_CUT["objective"])] = "critical"
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(in_logit, in_y)
        p_cal_nested[here] = iso.predict(logit[here])

    def summary(tiers, p_cal):
        dd = d.copy()
        dd["tier"] = tiers
        hc = np.isin(tiers, ["high", "critical"])
        inc = ev.incidents(dd)
        cal = ev.calibration(dd.assign(p_attack=p_cal))[1]   # same measure as the paper's calibration figures
        return {"high_critical": int(hc.sum()), "hc_late_alerts": int((hc & late).sum()),
                "hc_precision_late": float(late[hc].mean()), "hc_recall_late": float((hc & late).sum() / late.sum()),
                "incident_precision_late": inc["flagged_precision_late"], "incident_recall_late": inc["late_incident_recall"],
                "tier_counts": pd.Series(tiers).value_counts().to_dict(),
                "calibrated_mid_range_abs_gap": cal["mid_range_abs_gap"],
                "calibrated_mid_range_alerts": cal["mid_range_alerts"], "brier_calibrated": cal["brier"]}

    result = {"model": "v2 trained on refined labels (threshold 5), scored on refined labels",
              "cross_fitted": summary(pred["tier"].to_numpy(), ev.calibrated_loeo(d)),
              "nested": summary(tiers_nested, p_cal_nested),
              "tier_agreement": float((tiers_nested == pred["tier"].to_numpy()).mean()),
              "cutoffs": cuts, "raw_p_attack_note": float(np.mean(expit(logit)))}
    with open(os.path.join(OUT, "nested.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=float)
    print(json.dumps({k: result[k] for k in ("cross_fitted", "nested", "tier_agreement")}, indent=2, default=float))
    print(f"saved nested.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "ablations":
        ablations(sys.argv[2])
    elif sys.argv[1] == "nested":
        nested()
