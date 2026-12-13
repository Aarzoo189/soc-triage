"""Part F v2 - severity classifier with raw-log and sequence features, two-stage model, ablations.

Same protocol as part_f_severity.py (v1): leave-one-environment-out over the 8 environments,
the same training sample and class weighting, the same tier rules with cut-offs taken from the
other seven environments. What is new:

  * feature groups from part_f_features_v2.py: dns, auth, web, seq (added to the 28 v1 features)
  * a two-stage variant: the full model keeps its dirb / wpscan probabilities; a second model,
    trained without dirb and wpscan alerts, splits the remaining probability among benign and
    the other eight phases (so rare phases are not learned in the shadow of 1.7 M scan alerts)
  * isotonic calibration of P(attack), each environment calibrated on the other seven
  * ablations (with --ablation): v1 + each new group, v2 without template / cluster / ATT&CK
    features, and burst features only

The PRIMARY model is fixed in advance as "v2 full" (single model, all features); the others
are comparisons and are never chosen by their test results.

Writes soc_outputs/severity/run_v2/ (alert_severity.parquet of the primary model, features.parquet,
variants.csv, report.json); evaluate_severity.py then scores it like v1.

With --labels=refined, training and the variant table use the evidence-based labels from
part_a_label_refinement.py and everything is written to run_v2_refined/ instead.

--labels=refined_x2 / refined_x10 (2x / 10x rules, sensitivity checks) write run_v2_refined_x2/ and
run_v2_refined_x10/.

Run:  python part_f_severity_v2.py [--ablation] [--labels=refined|refined_x2|refined_x10]
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import expit, logsumexp, softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from common import ALERT_TEMPLATE_IDS, ALERTS_PARQUET, SEED, SEVERITY_DIR
from part_f_features_v2 import GROUPS, V2_CATEGORICAL, raw_features, stateful_features
from part_f_severity import (BURST, CATEGORICAL, HGB_PARAMS, PHASES, SIGNALS, STAGE_WEIGHT, assign_tiers,
                             build_features, training_sample)

RUN_DIR = os.path.join(SEVERITY_DIR, "run_v2")
SCANS = ["dirb", "wpscan"]
ATTACK_FEATURES = ["basis", "n_techniques"]  # plus the tactic_* columns


def build_v2(t0):
    """v1 features + v2 groups for all alerts (cached in run_v2/features.parquet)."""
    path = os.path.join(RUN_DIR, "features.parquet")
    if os.path.exists(path):
        feats = pd.read_parquet(path)
        return feats, [c for c in feats.columns if c.startswith("tactic_")]
    feats, tactic_cols = build_features()
    print(f"v1 features ready ({time.time() - t0:.0f}s)", flush=True)
    f = pq.ParquetFile(ALERTS_PARQUET)
    parts = []
    for g in range(f.num_row_groups):
        rg = f.read_row_group(g, columns=["raw_text", "wazuh_groups"]).to_pandas()
        parts.append(raw_features(rg["raw_text"].to_numpy(), rg["wazuh_groups"].to_numpy()))
        if g % 8 == 7:
            print(f"  raw-log features: row group {g + 1}/{f.num_row_groups} ({time.time() - t0:.0f}s)", flush=True)
    raw = pd.concat(parts, ignore_index=True)
    a = pd.read_parquet(ALERTS_PARQUET, columns=["scenario", "timestamp_epoch", "srcip", "host_ip"])
    entity = a["srcip"].fillna("host:" + a["host_ip"].fillna("?")).to_numpy()
    state = stateful_features(a["scenario"].to_numpy(), a["timestamp_epoch"].to_numpy(dtype=float), entity,
                              np.load(ALERT_TEMPLATE_IDS), raw["user"].to_numpy(), raw["auth_fail"].to_numpy(),
                              raw["auth_success"].to_numpy())
    v2 = pd.concat([raw.drop(columns="user"), state], axis=1)
    v2["src_prev_template"] = v2["src_prev_template"].where(v2["src_prev_template"] >= 0)
    feats = pd.concat([feats.reset_index(drop=True), v2.astype(np.float32)], axis=1)
    os.makedirs(RUN_DIR, exist_ok=True)
    feats.to_parquet(path, index=False)
    print(f"v2 features: {feats.shape[1]} columns ({time.time() - t0:.0f}s)", flush=True)
    return feats, tactic_cols


def fit(train, weights, columns):
    cat = [c in CATEGORICAL or c in V2_CATEGORICAL for c in columns]
    model = HistGradientBoostingClassifier(categorical_features=cat, **HGB_PARAMS)
    return model.fit(train[columns].to_numpy(np.float32), train["phase"].to_numpy(), sample_weight=weights)


def log_probs(model, df, columns):
    """Log-probabilities in PHASES order (classes the model never saw: -inf)."""
    raw = model.decision_function(df[columns].to_numpy(np.float32)).astype(np.float64)
    lp = raw - logsumexp(raw, axis=1, keepdims=True)
    out = np.full((len(df), len(PHASES)), -np.inf)
    for j, cls in enumerate(model.classes_):
        out[:, PHASES.index(cls)] = lp[:, j]
    return out


def two_stage(lp_full, lp_rest):
    """Keep the full model's dirb/wpscan log-probabilities; share the rest by the second model."""
    scan = [PHASES.index(p) for p in SCANS]
    other = [j for j in range(len(PHASES)) if j not in scan]
    log_rest_mass = logsumexp(lp_full[:, other], axis=1, keepdims=True)
    out = lp_full.copy()
    out[:, other] = log_rest_mass + lp_rest[:, other]
    return out


def scores(lp):
    b = PHASES.index("benign")
    attack = [j for j in range(len(PHASES)) if j != b]
    return np.exp(lp).astype(np.float32), logsumexp(lp[:, attack], axis=1) - lp[:, b]


def variant_metrics(name, logit, probs, feats, weights_vec):
    phase, y, env = feats["phase"].to_numpy(), feats["is_attack"].to_numpy(), feats["scenario"].to_numpy()
    tiers, stage, _ = assign_tiers(logit, probs, env, phase, weights_vec)
    late = np.array([STAGE_WEIGHT[p] for p in phase]) >= 0.6
    hc = np.isin(tiers, ["high", "critical"])
    pred = np.array(PHASES)[probs.argmax(axis=1)]
    row = {"variant": name, "roc_auc": roc_auc_score(y, logit), "pr_auc": average_precision_score(y, logit),
           "env_roc_auc_mean": np.mean([roc_auc_score(y[env == e], logit[env == e]) for e in np.unique(env)]),
           "macro_f1": f1_score(phase, pred, labels=PHASES, average="macro", zero_division=0),
           "high_critical": int(hc.sum()), "hc_precision_late": float(late[hc].mean()) if hc.any() else np.nan,
           "late_recall_hc": float((hc & late).sum() / late.sum())}
    benign = phase == "benign"
    for p in PHASES[1:]:
        sel = benign | (phase == p)
        row[f"pr_auc_{p}"] = average_precision_score(phase[sel] == p, logit[sel])
    return row, tiers, stage


# --labels value -> (column of refined_labels.parquet, run folder)
REFINED_RUNS = {"refined": ("phase_refined", "run_v2_refined"),            # 5x rule (primary)
                "refined_x2": ("phase_refined_x2", "run_v2_refined_x2"),   # sensitivity checks
                "refined_x10": ("phase_refined_x10", "run_v2_refined_x10")}


def use_refined_labels(feats, column="phase_refined"):
    """Swap in the evidence-based labels of part_a_label_refinement.py (default: 5x rule)."""
    refined = pd.read_parquet(os.path.join(common.OUT_DIR, "labels_refined", "refined_labels.parquet"),
                              columns=[column])[column].to_numpy()
    assert len(refined) == len(feats)
    feats = feats.copy()
    feats["phase"] = refined
    feats["is_attack"] = (refined != "benign").astype(int)
    return feats


def main(ablation, refined=None):
    global RUN_DIR
    t0 = time.time()
    os.makedirs(RUN_DIR, exist_ok=True)
    feats, tactic_cols = build_v2(t0)
    if refined:
        column, folder = REFINED_RUNS[refined]
        feats = use_refined_labels(feats, column)
        RUN_DIR = os.path.join(SEVERITY_DIR, folder)
        os.makedirs(RUN_DIR, exist_ok=True)
        feats.drop(columns=["attack_phase"], errors="ignore").to_parquet(os.path.join(RUN_DIR, "features.parquet"), index=False)
    v1 = CATEGORICAL + SIGNALS + tactic_cols + BURST
    v2_all = v1 + [c for g in GROUPS.values() for c in g]
    variants = {"v2 full": (v2_all, False), "v2 two-stage": (v2_all, True)}
    if ablation:
        variants = {"v1 (28 features, rerun)": (v1, False)}
        for g, cols in GROUPS.items():
            variants[f"v1 + {g}"] = (v1 + cols, False)
        variants["v2 without template_id"] = ([c for c in v2_all if c != "template_id"], False)
        variants["v2 without cluster"] = ([c for c in v2_all if c != "cluster"], False)
        variants["v2 without ATT&CK features"] = ([c for c in v2_all if c not in ATTACK_FEATURES + tactic_cols], False)
        variants["burst features only"] = (BURST, False)
    weights_vec = np.array([STAGE_WEIGHT[p] for p in PHASES], dtype=np.float32)

    n = len(feats)
    # ablation runs keep 9 variants in memory: float32 log-probabilities halve that (ranking is unaffected)
    oof = {name: np.zeros((n, len(PHASES)), dtype=np.float32 if ablation else np.float64) for name in variants}
    rng = np.random.RandomState(SEED)
    envs = sorted(feats["scenario"].unique())
    # each finished fold is saved, so an interrupted run resumes; the training sample is still
    # drawn for skipped folds, which keeps the random sequence identical to an uninterrupted run
    ckpt_dir = os.path.join(RUN_DIR, "checkpoints_ablation" if ablation else "checkpoints")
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
                print(f"[{i}/{len(envs)}] held out {held_out}: loaded from checkpoint", flush=True)
                continue
        test = feats[test_mask]
        rest = ~train["phase"].isin(SCANS).to_numpy()
        for name, (cols, staged) in variants.items():
            lp = log_probs(fit(train, w, cols), test, cols)
            if staged:
                lp = two_stage(lp, log_probs(fit(train[rest], w[rest], cols), test, cols))
            oof[name][test_mask] = lp
        np.savez(ckpt, **{f"v{j}": oof[name][test_mask] for j, name in enumerate(variants)})
        print(f"[{i}/{len(envs)}] held out {held_out}: {len(train):,} sampled rows, {len(variants)} variants "
              f"({time.time() - t0:.0f}s)", flush=True)

    rows = []
    primary = None
    for name, lp in oof.items():
        probs, logit = scores(lp)
        row, tiers, stage = variant_metrics(name, logit, probs, feats, weights_vec)
        rows.append(row)
        if name == "v2 full":
            primary = (probs, logit, tiers, stage)
    table = pd.DataFrame(rows)
    out_csv = os.path.join(RUN_DIR, "ablation.csv" if ablation else "variants.csv")
    table.to_csv(out_csv, index=False)

    if primary is not None:
        probs, logit, tiers, stage = primary
        env, y = feats["scenario"].to_numpy(), feats["is_attack"].to_numpy()
        p_cal = np.zeros(n)
        for e in np.unique(env):  # isotonic calibration, each environment from the other seven
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(logit[env != e], y[env != e])
            p_cal[env == e] = iso.predict(logit[env == e])
        alerts = pd.read_parquet(ALERTS_PARQUET, columns=["alert_uid"])
        out = pd.DataFrame({"alert_uid": alerts["alert_uid"], "scenario": env, "p_attack": expit(logit),
                            "p_attack_calibrated": p_cal, "attack_log_odds": logit,
                            "predicted_phase": np.array(PHASES)[probs.argmax(axis=1)],
                            "severity": probs @ weights_vec, "attack_stage": stage, "tier": tiers})
        for j, p in enumerate(PHASES):
            out[f"p_{p}"] = probs[:, j]
        out.to_parquet(os.path.join(RUN_DIR, "alert_severity.parquet"), index=False)
        with open(os.path.join(RUN_DIR, "report.json"), "w", encoding="utf-8") as f:
            json.dump({"primary": "v2 full", "features": v2_all, "n_features": len(v2_all), "hgb_params": HGB_PARAMS,
                       "variants": rows, "tier_counts": pd.Series(tiers).value_counts().to_dict()}, f, indent=2,
                      default=float)

    pd.set_option("display.width", 250)
    print(table.round(4).to_string(index=False))
    print(f"saved {out_csv} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    chosen = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--labels=")]
    main("--ablation" in sys.argv, refined=chosen[0] if chosen else None)
