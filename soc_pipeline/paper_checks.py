"""Checks and extra analyses for the paper that need only saved predictions (no retraining).

Writes soc_outputs/research_results/paper_checks/:
  stage_weights.csv        queue composition when the stage weights are varied (primary model, refined labels)
  poisson_refinement.csv   Table VI with an exact Poisson test added to the enrichment rule
  recall_at_k.csv          late-stage recall and count of every ranking over a range of queue sizes
  env_intervals.csv        95% intervals over environments (bootstrap of environments) for Table III
  per_environment.csv      PR-AUC without scans and H/C recall per environment, for every Table III row
  paired_threshold.csv     paired environment-bootstrap intervals for the Table VII differences
  wazuh_ties.csv           Wazuh-level baseline with ties broken at random, 20 draws
  cracking_windows.csv     AMiner resource-monitoring and other alerts inside the cracking windows
  summary.json             the numbers quoted in the paper

Run:  python paper_checks.py
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.metrics import average_precision_score

import evaluate_severity as ev
from common import ALERT_TEMPLATE_IDS, ALERTS_PARQUET, LABELS_CSV, OUT_DIR, SEED, SEVERITY_DIR
from part_a_label_refinement import union_hours
from part_f_severity import PHASES, STAGE_WEIGHT, assign_tiers, canonical_phase

DEST = os.path.join(OUT_DIR, "research_results", "paper_checks")
SCANS = ["dirb", "wpscan"]
RUNS = {"v1 (28 features)": "run_v1_baseline", "v2 (50 features)": "run_v2",
        "v2 trained on refined labels": "run_v2_refined"}
LABELS = {"original": "original", "refined": "refined"}
N_BOOT = 200
summary = {}


def pr_auc_wo_scans(d, idx=None):
    g = d if idx is None else d.iloc[idx]
    rest = ~g["phase"].isin(SCANS).to_numpy()
    return average_precision_score(g["attack"].to_numpy()[rest], g["logit"].to_numpy()[rest])


def stage_weights():
    """Primary model on refined labels: tiers recomputed with other stage weights (cut-offs unchanged)."""
    d = ev.load(os.path.join(SEVERITY_DIR, "run_v2_refined"), "refined")
    pred = pd.read_parquet(os.path.join(SEVERITY_DIR, "run_v2_refined", "alert_severity.parquet"),
                           columns=[f"p_{p}" for p in PHASES])
    probs = pred.to_numpy()
    env, phase, late = d["env"].to_numpy(), d["phase"].to_numpy(), d["late"].to_numpy()
    settings = {"paper (0.25 / 0.6 / 1.0)": (0.25, 0.6, 1.0), "reconnaissance 0.1": (0.1, 0.6, 1.0),
                "reconnaissance 0.4": (0.4, 0.6, 1.0), "foothold 0.5": (0.25, 0.5, 1.0),
                "foothold 0.7": (0.25, 0.7, 1.0), "objective 0.8": (0.25, 0.6, 0.8),
                "equal for foothold and objective (0.25 / 0.8 / 0.8)": (0.25, 0.8, 0.8)}
    group = {"benign": "benign", "network_scans": "recon", "service_scans": "recon", "dirb": "recon", "wpscan": "recon",
             "webshell": "foothold", "cracking": "foothold", "reverse_shell": "foothold",
             "privilege_escalation": "objective", "service_stop": "objective", "dnsteal": "objective"}
    rows = []
    for name, (r, f, o) in settings.items():
        w = {"benign": 0.0, **{p: {"recon": r, "foothold": f, "objective": o}[group[p]] for p in PHASES[1:]}}
        wv = np.array([w[p] for p in PHASES])
        tiers, _, _ = assign_tiers(d["logit"].to_numpy(), probs, env, phase, wv)
        hc = np.isin(tiers, ["high", "critical"])
        comp = pd.Series(phase[hc]).map(group).value_counts()
        rows.append({"weights": name, "critical": int((tiers == "critical").sum()), "high": int((tiers == "high").sum()),
                     "high_critical": int(hc.sum()), "late_in_hc": int((hc & late).sum()),
                     "hc_precision_late": float(late[hc].mean()), "hc_recall_late": float((hc & late).sum() / late.sum()),
                     **{f"hc_true_{k}": int(comp.get(k, 0)) for k in ["benign", "recon", "foothold", "objective"]}})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(DEST, "stage_weights.csv"), index=False)
    summary["stage_weights"] = t.to_dict("records")
    print(t.round(3).to_string(index=False), flush=True)


def poisson_refinement():
    """Enrichment rule with an exact one-sided Poisson test on counts added."""
    a = pd.read_parquet(ALERTS_PARQUET, columns=["scenario", "timestamp_epoch", "attack_phase"])
    a["template"] = np.load(ALERT_TEMPLATE_IDS)
    a["phase"] = a["attack_phase"].map(canonical_phase)
    labels = pd.read_csv(LABELS_CSV)
    keep = {k: np.zeros(len(a), bool) for k in ["ratio5", "ratio5_poisson", "poisson_only"]}
    for env, g in a.groupby("scenario"):
        w = labels[labels["scenario"] == env]
        span = (g["timestamp_epoch"].max() - g["timestamp_epoch"].min()) / 3600
        quiet_hours = max(span - union_hours(zip(w["start"], w["end"])), 1e-9)
        quiet_rate = g[g["phase"] == "benign"].groupby("template").size() / quiet_hours
        for ph, gp in g[g["phase"] != "benign"].groupby("phase"):
            win = w[w["attack"] == ph]
            hours = max(union_hours(zip(win["start"], win["end"])), 1e-9)
            n_in = gp.groupby("template").size()
            lam = quiet_rate.reindex(n_in.index).fillna(0.0)
            ratio = (n_in / hours) / lam.replace(0, np.nan)
            ratio = ratio.fillna(np.inf)
            p = pd.Series(poisson.sf(n_in.to_numpy() - 1, lam.to_numpy() * hours), index=n_in.index)
            p[lam == 0] = 0.0
            sig = (p < 0.01) & (n_in >= 3)
            for k, rule in {"ratio5": ratio >= 5, "ratio5_poisson": (ratio >= 5) & sig, "poisson_only": sig}.items():
                keep[k][gp.index] = gp["template"].map(rule).to_numpy(dtype=bool)
    rows = []
    late_phases = [p for p in PHASES if STAGE_WEIGHT[p] >= 0.6]
    for ph in [p for p in PHASES if p != "benign"]:
        m = (a["phase"] == ph).to_numpy()
        rows.append({"phase": ph, "original": int(m.sum()), **{k: int((m & v).sum()) for k, v in keep.items()}})
    t = pd.DataFrame(rows)
    late = t[t["phase"].isin(late_phases)].sum(numeric_only=True)
    t = pd.concat([t, pd.DataFrame([{"phase": "all late-stage", **late.to_dict()}])], ignore_index=True)
    t.to_csv(os.path.join(DEST, "poisson_refinement.csv"), index=False)
    summary["poisson_refinement"] = t.to_dict("records")
    print(t.to_string(index=False), flush=True)


def recall_and_intervals():
    budgets = [500, 1000, 2000, 3972, 5000, 7656, 8301, 10000, 15000, 25000, 50000, 100000]
    rows, env_rows, per_env, ties = [], [], [], []
    stash = {}
    for model, folder in RUNS.items():
        for lab in LABELS:
            t0 = time.time()
            d = ev.load(os.path.join(SEVERITY_DIR, folder), lab)
            env, late = d["env"].to_numpy(), d["late"].to_numpy()
            rng = np.random.RandomState(SEED)
            tie = rng.random(len(d))
            rankers = {"severity model": np.column_stack([d["tier"].map(ev.TIER_RANK), d["severity"]]),
                       "Wazuh rule level": np.column_stack([np.nan_to_num(d["level"], nan=-1)]),
                       "template prior": np.column_stack([ev.template_prior(d)]),
                       "source alert count (10 min)": np.column_stack([np.nan_to_num(d["burst"], nan=-1)])}
            k_model = int(d["tier"].isin(["high", "critical"]).sum())
            for name, keys in rankers.items():
                order = np.lexsort([tie] + [-keys[:, j] for j in range(keys.shape[1] - 1, -1, -1)])
                cum = np.cumsum(late[order])
                for k in sorted(set(budgets + [k_model])):
                    rows.append({"model": model, "labels": lab, "ranking": name, "K": k, "is_model_queue_size": k == k_model,
                                 "late_in_top_k": int(cum[k - 1]), "late_recall": float(cum[k - 1] / late.sum())})
            # Wazuh baseline with ties re-drawn 20 times
            lvl = np.nan_to_num(d["level"], nan=-1)
            draws = []
            for s in range(20):
                o = np.lexsort([np.random.RandomState(1000 + s).random(len(d)), -lvl])
                draws.append(int(late[o[:k_model]].sum()))
            ties.append({"model": model, "labels": lab, "K": k_model, "single_draw_used_in_paper": int(late[np.lexsort([tie, -lvl])[:k_model]].sum()),
                         "mean_of_20_draws": float(np.mean(draws)), "min": int(min(draws)), "max": int(max(draws))})
            # bootstrap over environments
            hc = d["tier"].isin(["high", "critical"]).to_numpy()
            envs = np.unique(env)
            idx = {e: np.flatnonzero(env == e) for e in envs}
            rs = np.random.RandomState(SEED)
            pr, rec = [], []
            for _ in range(N_BOOT):
                pick = rs.choice(envs, len(envs))
                ii = np.concatenate([idx[e] for e in pick])
                pr.append(pr_auc_wo_scans(d, ii))
                rec.append((hc[ii] & late[ii]).sum() / max(late[ii].sum(), 1))
            env_rows.append({"model": model, "labels": lab, "pr_auc_wo_scans": pr_auc_wo_scans(d),
                             "pr_auc_ci_low": float(np.percentile(pr, 2.5)), "pr_auc_ci_high": float(np.percentile(pr, 97.5)),
                             "hc_recall_late": float((hc & late).sum() / late.sum()),
                             "hc_recall_ci_low": float(np.percentile(rec, 2.5)), "hc_recall_ci_high": float(np.percentile(rec, 97.5))})
            for e in envs:
                g = d.iloc[idx[e]]
                rest = ~g["phase"].isin(SCANS).to_numpy()
                y = g["attack"].to_numpy()[rest]
                per_env.append({"model": model, "labels": lab, "environment": e, "late_alerts": int(late[idx[e]].sum()),
                                "pr_auc_wo_scans": float(average_precision_score(y, g["logit"].to_numpy()[rest])) if y.any() else np.nan,
                                "hc_recall_late": float((hc[idx[e]] & late[idx[e]]).sum() / late[idx[e]].sum()) if late[idx[e]].any() else np.nan})
            if lab == "original":
                stash[folder] = d[["env", "phase", "attack", "logit"]].copy()
            print(f"{model} / {lab}: done ({time.time() - t0:.0f}s)", flush=True)
            del d
    pd.DataFrame(rows).to_csv(os.path.join(DEST, "recall_at_k.csv"), index=False)
    pd.DataFrame(env_rows).to_csv(os.path.join(DEST, "env_intervals.csv"), index=False)
    pd.DataFrame(per_env).to_csv(os.path.join(DEST, "per_environment.csv"), index=False)
    pd.DataFrame(ties).to_csv(os.path.join(DEST, "wazuh_ties.csv"), index=False)
    summary["env_intervals"] = env_rows
    summary["wazuh_ties"] = ties
    print(pd.DataFrame(env_rows).round(3).to_string(index=False))
    print(pd.DataFrame(ties).to_string(index=False), flush=True)
    return stash.get("run_v2")


def paired_threshold(base):
    """Refined-label models (2x, 5x, 10x) against v2 trained on original labels, all scored on original labels."""
    env = base["env"].to_numpy()
    envs = np.unique(env)
    idx = {e: np.flatnonzero(env == e) for e in envs}
    rest = ~base["phase"].isin(SCANS).to_numpy()
    y = base["attack"].to_numpy()
    rows = []
    for name, folder in {"threshold 2": "run_v2_refined_x2", "threshold 5": "run_v2_refined",
                         "threshold 10": "run_v2_refined_x10"}.items():
        other = pd.read_parquet(os.path.join(SEVERITY_DIR, folder, "alert_severity.parquet"),
                                columns=["attack_log_odds"])["attack_log_odds"].to_numpy()
        rs = np.random.RandomState(SEED)
        diffs = []
        for _ in range(N_BOOT):
            ii = np.concatenate([idx[e] for e in rs.choice(envs, len(envs))])
            ii = ii[rest[ii]]
            diffs.append(average_precision_score(y[ii], other[ii]) - average_precision_score(y[ii], base["logit"].to_numpy()[ii]))
        point = average_precision_score(y[rest], other[rest]) - average_precision_score(y[rest], base["logit"].to_numpy()[rest])
        per = [average_precision_score(y[idx[e]][rest[idx[e]]], other[idx[e]][rest[idx[e]]]) -
               average_precision_score(y[idx[e]][rest[idx[e]]], base["logit"].to_numpy()[idx[e]][rest[idx[e]]]) for e in envs]
        rows.append({"trained with": name, "difference_pr_auc_wo_scans": float(point),
                     "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5)),
                     "environments_better": int(sum(x > 0 for x in per)), "environments": len(envs)})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(DEST, "paired_threshold.csv"), index=False)
    summary["paired_threshold"] = rows
    print(t.round(4).to_string(index=False), flush=True)


def cracking_windows():
    a = pd.read_parquet(ALERTS_PARQUET, columns=["scenario", "timestamp_epoch", "detector_source", "component_category", "title"])
    labels = pd.read_csv(LABELS_CSV)
    rows = []
    for env, g in a.groupby("scenario"):
        w = labels[(labels["scenario"] == env) & (labels["attack"] == "cracking")]
        if not len(w):
            continue
        allw = labels[labels["scenario"] == env]
        t = g["timestamp_epoch"].to_numpy()
        inside = np.zeros(len(g), bool)
        for s, e in zip(w["start"], w["end"]):
            inside |= (t >= s) & (t <= e)
        busy = np.zeros(len(g), bool)
        for s, e in zip(allw["start"], allw["end"]):
            busy |= (t >= s) & (t <= e)
        win_h = union_hours(zip(w["start"], w["end"]))
        quiet_h = (t.max() - t.min()) / 3600 - union_hours(zip(allw["start"], allw["end"]))
        metric = (g["component_category"] == "system_metric").to_numpy()
        am = (g["detector_source"] == "aminer").to_numpy()
        rows.append({"environment": env, "window_hours": win_h,
                     "aminer_resource_alerts_in_window": int((metric & inside).sum()),
                     "aminer_resource_alerts_per_hour_quiet": float((metric & ~busy).sum() / quiet_h),
                     "aminer_alerts_in_window": int((am & inside).sum()),
                     "aminer_alerts_per_hour_quiet": float((am & ~busy).sum() / quiet_h),
                     "resource_alert_titles_in_window": "; ".join(sorted(g.loc[metric & inside, "title"].unique()))[:300]})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(DEST, "cracking_windows.csv"), index=False)
    summary["cracking_windows"] = rows
    summary["aminer_resource_alerts_total"] = int((a["component_category"] == "system_metric").sum())
    print(t.drop(columns="resource_alert_titles_in_window").round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    os.makedirs(DEST, exist_ok=True)
    t0 = time.time()
    cracking_windows()
    poisson_refinement()
    stage_weights()
    base = recall_and_intervals()
    paired_threshold(base)
    with open(os.path.join(DEST, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"done in {time.time() - t0:.0f}s")
