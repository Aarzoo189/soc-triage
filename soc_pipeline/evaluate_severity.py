"""Extended evaluation of a severity run (Part F), fixed in advance for every run compared.

Reads a run's out-of-environment predictions (alert_severity.parquet) and writes, to
<run dir>/evaluation/:
  per_class.csv          precision / recall / F1 / support per phase (argmax phase vs true phase)
  per_phase_ranking.csv  ROC-AUC and PR-AUC of the attack score, each phase vs benign, with
                         bootstrap 95% intervals and the per-environment mean and minimum
  queue_budget.csv       analyst queue of K alerts: late-stage recall and precision for the
                         run's ranking and for baselines (Wazuh level, template prior, burst)
  by_environment.csv     ROC-AUC / PR-AUC and High/Critical precision per environment
  calibration.csv        reliability table of p_attack (10 bins), raw and after isotonic
                         calibration fitted on the other seven environments
  summary.json           the headline numbers, including results without dirb and wpscan,
                         the de-duplicated High/Critical queue and incident-level scores

Definitions (decided before any comparison):
  true phase      canonical_phase of the time-window label (furthest stage if overlapping)
  attack          true phase != benign
  late stage      foothold or objective phase (stage weight >= 0.6)
  run ranking     tier (critical > high > medium > low), ties broken by severity score
  template prior  share of late-stage alerts per template in the OTHER seven environments
                  (no information from the environment being scored)
  queue item      High/Critical alerts of one alert type and source (or host) in one
                  10-minute bucket of one environment
  incident        alerts of one source (or host) in one environment with gaps <= 30 min;
                  priority = highest tier; late-stage if it holds a late-stage alert
  bootstrap       200 resamples of alerts within each phase/benign pair for the ranking
                  metrics (50 for dirb and wpscan, which have 50k+ alerts), and 1,000 of
                  environments for macro-F1 and queue metrics; 95% percentile intervals

Run:  python evaluate_severity.py [run dir] [--labels=refined]   (default: soc_outputs/severity, original labels)
      --labels=refined scores against the evidence-based labels (5x rule) and writes evaluation_refined_labels/;
      --labels=refined_x2 / refined_x10 use the 2x / 10x rules (evaluation_refined_x2_labels/, ...)
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support, roc_auc_score

from common import ALERT_TEMPLATE_IDS, ALERTS_PARQUET, OUT_DIR, SEED, SEVERITY_DIR
from part_f_severity import PHASES, STAGE_WEIGHT, canonical_phase

TIER_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}
BUDGETS = [1000, 2500, 5000, 10000, 25000]
N_BOOT = 1000      # environment bootstrap (cheap: per-environment counts)
N_BOOT_RANK = 200  # alert bootstrap of ROC-AUC / PR-AUC (50 for the two scanning phases)
SCANS = {"dirb", "wpscan"}


# label set -> (column of refined_labels.parquet, output folder); "refined" is the 5x rule
LABEL_SETS = {"original": (None, "evaluation"),
              "refined": ("phase_refined", "evaluation_refined_labels"),
              "refined_x2": ("phase_refined_x2", "evaluation_refined_x2_labels"),
              "refined_x10": ("phase_refined_x10", "evaluation_refined_x10_labels")}


def load(run_dir, labels="original"):
    pred = pd.read_parquet(os.path.join(run_dir, "alert_severity.parquet"))
    a = pd.read_parquet(ALERTS_PARQUET, columns=["alert_uid", "attack_phase", "scenario", "severity_level",
                                                 "timestamp_epoch", "srcip", "host_ip"])
    assert (pred["alert_uid"].to_numpy() == a["alert_uid"].to_numpy()).all(), "prediction rows out of order"
    feats = pd.read_parquet(os.path.join(run_dir, "features.parquet"), columns=["src_count_10min"])
    d = pd.DataFrame({
        "env": a["scenario"].to_numpy(), "phase": a["attack_phase"].map(canonical_phase).to_numpy(),
        "level": a["severity_level"].to_numpy(dtype=float), "template": np.load(ALERT_TEMPLATE_IDS),
        "burst": feats["src_count_10min"].to_numpy(dtype=float),
        "tier": pred["tier"].to_numpy(), "logit": pred["attack_log_odds"].to_numpy(),
        "severity": pred["severity"].to_numpy(), "p_attack": pred["p_attack"].to_numpy(),
        "pred_phase": pred["predicted_phase"].to_numpy(),
        "t": a["timestamp_epoch"].to_numpy(), "entity": a["srcip"].fillna("host:" + a["host_ip"].fillna("?")).to_numpy(),
    })
    column = LABEL_SETS[labels][0]
    if column:
        d["phase"] = pd.read_parquet(os.path.join(OUT_DIR, "labels_refined", "refined_labels.parquet"),
                                     columns=[column])[column].to_numpy()
    d["attack"] = d["phase"] != "benign"
    d["late"] = d["phase"].map(STAGE_WEIGHT).to_numpy() >= 0.6
    return d


def ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def per_class(d):
    p, r, f, s = precision_recall_fscore_support(d["phase"], d["pred_phase"], labels=PHASES, zero_division=0)
    table = pd.DataFrame({"phase": PHASES, "precision": p, "recall": r, "f1": f, "support": s})
    macro = f1_score(d["phase"], d["pred_phase"], labels=PHASES, average="macro", zero_division=0)
    weighted = f1_score(d["phase"], d["pred_phase"], labels=PHASES, average="weighted", zero_division=0)
    # environment bootstrap of macro-F1 from per-environment confusion counts
    envs = sorted(d["env"].unique())
    k = len(PHASES)
    idx = {p: i for i, p in enumerate(PHASES)}
    conf = {e: np.zeros((k, k)) for e in envs}
    for e, g in d.groupby("env"):
        np.add.at(conf[e], (g["phase"].map(idx).to_numpy(), g["pred_phase"].map(idx).to_numpy()), 1)
    rng = np.random.RandomState(SEED)
    boots = []
    for _ in range(N_BOOT):
        m = sum(conf[e] for e in rng.choice(envs, len(envs)))
        tp, pred_n, true_n = np.diag(m), m.sum(axis=0), m.sum(axis=1)
        prec = np.divide(tp, pred_n, out=np.zeros(k), where=pred_n > 0)
        rec = np.divide(tp, true_n, out=np.zeros(k), where=true_n > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
        boots.append(f1[true_n > 0].mean())
    return table, {"macro_f1": float(macro), "macro_f1_ci_env": ci(boots), "weighted_f1": float(weighted)}


def ranking(d):
    rng = np.random.RandomState(SEED)
    rows = []
    benign = d["phase"].to_numpy() == "benign"
    score = d["logit"].to_numpy()
    env = d["env"].to_numpy()
    for p in PHASES[1:]:
        pos = d["phase"].to_numpy() == p
        sel = benign | pos
        y, s = pos[sel], score[sel]
        bi, pi = np.flatnonzero(~y), np.flatnonzero(y)
        roc_b, pr_b = [], []
        for _ in range(N_BOOT_RANK if pi.size < 50_000 else 50):
            i = np.concatenate([rng.choice(bi, bi.size), rng.choice(pi, pi.size)])
            roc_b.append(roc_auc_score(y[i], s[i]))
            pr_b.append(average_precision_score(y[i], s[i]))
        per_env = [(roc_auc_score(pos[(env == e) & sel], score[(env == e) & sel]),
                    average_precision_score(pos[(env == e) & sel], score[(env == e) & sel]))
                   for e in np.unique(env) if pos[env == e].sum() >= 5]
        rows.append({"phase": p, "alerts": int(pi.size), "prevalence_vs_benign": float(y.mean()),
                     "roc_auc": float(roc_auc_score(y, s)), "roc_auc_ci": ci(roc_b),
                     "pr_auc": float(average_precision_score(y, s)), "pr_auc_ci": ci(pr_b),
                     "pr_auc_random": float(y.mean()),
                     "envs_with_5plus": len(per_env),
                     "roc_auc_env_mean": float(np.mean([r for r, _ in per_env])) if per_env else np.nan,
                     "roc_auc_env_min": float(np.min([r for r, _ in per_env])) if per_env else np.nan,
                     "pr_auc_env_mean": float(np.mean([q for _, q in per_env])) if per_env else np.nan})
    return pd.DataFrame(rows)


def template_prior(d):
    """Late-stage share of each template, learned on the other seven environments."""
    out = np.zeros(len(d))
    for e in d["env"].unique():
        here = (d["env"] == e).to_numpy()
        rate = d.loc[~here].groupby("template")["late"].mean()
        out[here] = d.loc[here, "template"].map(rate).fillna(0).to_numpy()
    return out


def queue(d, k_tier):
    rng = np.random.RandomState(SEED)
    tie = rng.random(len(d))
    rankers = {
        "run: tier then severity": np.column_stack([d["tier"].map(TIER_RANK), d["severity"]]),
        "run: attack log-odds only": np.column_stack([d["logit"]]),
        "baseline: Wazuh rule level": np.column_stack([np.nan_to_num(d["level"], nan=-1)]),
        "baseline: template prior (other envs)": np.column_stack([template_prior(d)]),
        "baseline: source burst (10 min)": np.column_stack([np.nan_to_num(d["burst"], nan=-1)]),
    }
    late, attack, env = d["late"].to_numpy(), d["attack"].to_numpy(), d["env"].to_numpy()
    envs = np.unique(env)
    rows = []
    for name, keys in rankers.items():
        order = np.lexsort([tie] + [-keys[:, j] for j in range(keys.shape[1] - 1, -1, -1)])
        for k in sorted(set(BUDGETS + [k_tier])):
            top = np.zeros(len(d), bool)
            top[order[:k]] = True
            # environment bootstrap of late-stage recall at this budget (top-K kept fixed)
            hit = {e: (top & late & (env == e)).sum() for e in envs}
            tot = {e: (late & (env == e)).sum() for e in envs}
            boots = []
            for _ in range(N_BOOT):
                pick = rng.choice(envs, len(envs))
                boots.append(sum(hit[e] for e in pick) / max(sum(tot[e] for e in pick), 1))
            rows.append({"ranking": name, "K": k, "late_stage_in_top": int((top & late).sum()),
                         "late_stage_recall": float((top & late).sum() / late.sum()),
                         "late_stage_recall_ci_env": ci(boots),
                         "late_stage_precision": float((top & late).sum() / k),
                         "attack_precision": float((top & attack).sum() / k)})
    return pd.DataFrame(rows)


def by_environment(d):
    rows = []
    for e, g in d.groupby("env"):
        hc = g["tier"].isin(["high", "critical"])
        rows.append({"environment": e, "alerts": len(g), "attack_share": float(g["attack"].mean()),
                     "roc_auc": float(roc_auc_score(g["attack"], g["logit"])),
                     "pr_auc": float(average_precision_score(g["attack"], g["logit"])),
                     "high_critical": int(hc.sum()),
                     "high_critical_precision_attack": float(g.loc[hc, "attack"].mean()) if hc.any() else np.nan,
                     "high_critical_precision_late": float(g.loc[hc, "late"].mean()) if hc.any() else np.nan,
                     "late_stage_recall": float((hc & g["late"]).sum() / max(g["late"].sum(), 1))})
    return pd.DataFrame(rows)


def calibration(d):
    p, y = d["p_attack"].to_numpy(), d["attack"].to_numpy()
    b = np.clip((p * 10).astype(int), 0, 9)
    t = pd.DataFrame({"bin": b, "p": p, "y": y}).groupby("bin").agg(alerts=("y", "size"), mean_p=("p", "mean"),
                                                                   share_attack=("y", "mean"))
    ece = float((t["alerts"] / len(p) * (t["mean_p"] - t["share_attack"]).abs()).sum())
    mid = (p >= 0.1) & (p < 0.9)
    mid_ece = float(np.abs(pd.DataFrame({"b": b[mid], "p": p[mid], "y": y[mid]}).groupby("b")
                           .apply(lambda g: (g.p.mean() - g.y.mean()) * len(g)).sum()) / max(mid.sum(), 1))
    return t.reset_index(), {"ece": ece, "brier": float(np.mean((p - y) ** 2)), "mid_range_abs_gap": mid_ece,
                             "mid_range_alerts": int(mid.sum())}


def calibrated_loeo(d):
    """Isotonic map from attack log-odds to P(attack); each environment uses a map fitted on
    the other seven environments' out-of-environment scores."""
    out = np.zeros(len(d))
    env, logit, y = d["env"].to_numpy(), d["logit"].to_numpy(), d["attack"].to_numpy()
    for e in np.unique(env):
        here = env == e
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(logit[~here], y[~here])
        out[here] = iso.predict(logit[here])
    return out


def dedup_queue(d, hc):
    """High/Critical alerts collapsed into queue items: same environment, alert type and source
    (or host) within the same 10-minute bucket. An item is late-stage / attack if any alert is."""
    q = d.loc[hc, ["env", "template", "entity", "t", "late", "attack"]].copy()
    q["bucket"] = (q["t"] // 600).astype(np.int64)
    items = q.groupby(["env", "template", "entity", "bucket"]).agg(late=("late", "max"), attack=("attack", "max"))
    return {"alerts": int(hc.sum()), "items": int(len(items)), "item_precision_late": float(items["late"].mean()),
            "item_precision_attack": float(items["attack"].mean())}


def incidents(d, gap=1800):
    """Alerts of one source (or host, when there is no source IP) in one environment, split where
    two consecutive alerts are more than `gap` seconds apart. Incident priority = its highest tier;
    an incident is late-stage if it contains a late-stage alert."""
    order = np.lexsort((d["t"].to_numpy(), d["entity"].to_numpy(), d["env"].to_numpy()))
    env, ent, t = d["env"].to_numpy()[order], d["entity"].to_numpy()[order], d["t"].to_numpy()[order]
    new = np.r_[True, (env[1:] != env[:-1]) | (ent[1:] != ent[:-1]) | (np.diff(t) > gap)]
    inc = np.empty(len(d), np.int64)
    inc[order] = np.cumsum(new) - 1
    g = pd.DataFrame({"inc": inc, "tier": d["tier"].map(TIER_RANK), "late": d["late"], "attack": d["attack"],
                      "level": np.nan_to_num(d["level"], nan=-1), "severity": d["severity"]}).groupby("inc")
    I = g.agg(tier=("tier", "max"), late=("late", "max"), attack=("attack", "max"), level=("level", "max"),
              severity=("severity", "max"), alerts=("tier", "size"))
    flagged = I["tier"] >= TIER_RANK["high"]
    n = int(flagged.sum())
    rng = np.random.RandomState(SEED)
    base = I.assign(r=rng.random(len(I))).sort_values(["level", "r"], ascending=False).head(n)
    return {"gap_seconds": gap, "incidents": int(len(I)), "late_stage_incidents": int(I["late"].sum()),
            "flagged_high_critical": n,
            "flagged_precision_late": float(I.loc[flagged, "late"].mean()),
            "flagged_precision_attack": float(I.loc[flagged, "attack"].mean()),
            "late_incident_recall": float((flagged & I["late"]).sum() / I["late"].sum()),
            "wazuh_same_budget_precision_late": float(base["late"].mean()),
            "wazuh_same_budget_late_incident_recall": float(base["late"].sum() / I["late"].sum())}


def main(run_dir, labels="original"):
    out_dir = os.path.join(run_dir, LABEL_SETS[labels][1])
    os.makedirs(out_dir, exist_ok=True)
    d = load(run_dir, labels)
    hc = d["tier"].isin(["high", "critical"]).to_numpy()

    pc, f1s = per_class(d)
    rk = ranking(d)
    qb = queue(d, int(hc.sum()))
    be = by_environment(d)
    cal, cal_s = calibration(d)
    d_cal = d.assign(p_attack=calibrated_loeo(d))
    cal_iso, cal_iso_s = calibration(d_cal)
    cal = cal.merge(cal_iso, on="bin", how="outer", suffixes=("", "_calibrated"))
    no_scan = ~d["phase"].isin(SCANS).to_numpy()
    summary = {
        "run": os.path.abspath(run_dir), "alerts": len(d), "attack_share": float(d["attack"].mean()),
        "pooled_roc_auc": float(roc_auc_score(d["attack"], d["logit"])),
        "pooled_pr_auc": float(average_precision_score(d["attack"], d["logit"])),
        "env_roc_auc_mean": float(be["roc_auc"].mean()), "env_roc_auc_sd": float(be["roc_auc"].std()),
        "env_roc_auc_min": float(be["roc_auc"].min()),
        "without_dirb_wpscan": {
            "alerts": int(no_scan.sum()), "attack_share": float(d.loc[no_scan, "attack"].mean()),
            "roc_auc": float(roc_auc_score(d.loc[no_scan, "attack"], d.loc[no_scan, "logit"])),
            "pr_auc": float(average_precision_score(d.loc[no_scan, "attack"], d.loc[no_scan, "logit"]))},
        **f1s,
        "high_critical": int(hc.sum()),
        "high_critical_precision_attack": float(d.loc[hc, "attack"].mean()),
        "high_critical_precision_late": float(d.loc[hc, "late"].mean()),
        "late_stage_alerts": int(d["late"].sum()),
        "late_stage_recall_high_critical": float((hc & d["late"]).sum() / d["late"].sum()),
        "calibration": cal_s,
        "calibration_isotonic_loeo": cal_iso_s,
        "queue_dedup": dedup_queue(d, hc),
        "incidents_30min": incidents(d),
    }
    pc.to_csv(os.path.join(out_dir, "per_class.csv"), index=False)
    rk.to_csv(os.path.join(out_dir, "per_phase_ranking.csv"), index=False)
    qb.to_csv(os.path.join(out_dir, "queue_budget.csv"), index=False)
    be.to_csv(os.path.join(out_dir, "by_environment.csv"), index=False)
    cal.to_csv(os.path.join(out_dir, "calibration.csv"), index=False)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)

    pd.set_option("display.width", 220)
    print(json.dumps({k: v for k, v in summary.items() if k != "run"}, indent=1, default=float))
    print(pc.round(3).to_string(index=False))
    print(rk[["phase", "alerts", "roc_auc", "pr_auc", "pr_auc_ci", "pr_auc_random"]].round(3).to_string(index=False))
    k_tier = int(hc.sum())
    print(qb[qb["K"] == k_tier][["ranking", "K", "late_stage_in_top", "late_stage_recall", "late_stage_precision"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    chosen = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--labels=")]
    main(args[0] if args else SEVERITY_DIR, chosen[0] if chosen else "original")
