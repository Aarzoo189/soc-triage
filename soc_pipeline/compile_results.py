"""Collects the research results into one place: soc_outputs/research_results/.

  severity_runs.csv     v1, v2 and v2-refined, each scored on the original and the refined labels
                        (plus the 2x / 10x sensitivity rows, when they exist)
  label_rule_sensitivity.csv  v2 trained on the 2x / 5x / 10x refined labels, scored on every label set
  ablation.csv          the v2 feature ablation (copied from run_v2/ablation.csv)
  clustering.csv        the fair clustering comparison (copied from evaluation/fair_comparison.csv)
  cards.csv             the analyst-card comparison (copied from rag/v2/comparison.csv)
  label_refinement.csv  alerts kept per phase under the 2x / 5x / 10x rules
  RESULTS.md            all of the above as readable tables, with the source file of every number

Only reads existing outputs; run it after the experiments.

Run:  python compile_results.py
"""

import common  # noqa: F401

import json
import os
import shutil

import pandas as pd

from common import EVAL_DIR, OUT_DIR, RAG_DIR, SEVERITY_DIR

DEST = os.path.join(OUT_DIR, "research_results")
RUNS = {"v1 (28 features)": "run_v1_baseline", "v2 (50 features)": "run_v2",
        "v2 trained on refined labels": "run_v2_refined",
        "v2 trained on refined labels (2x rule)": "run_v2_refined_x2",
        "v2 trained on refined labels (10x rule)": "run_v2_refined_x10"}
LABEL_DIRS = {"original labels": "evaluation", "refined labels": "evaluation_refined_labels",
              "refined labels (2x rule)": "evaluation_refined_x2_labels",
              "refined labels (10x rule)": "evaluation_refined_x10_labels"}
MAIN_RUNS = list(RUNS)[:3]
MAIN_LABELS = list(LABEL_DIRS)[:2]
# label-rule sensitivity: models trained on each refined rule, scored on every label set
SENSITIVITY = {"v2 trained on refined labels (2x rule)": "2x", "v2 trained on refined labels": "5x",
               "v2 trained on refined labels (10x rule)": "10x"}
SENSITIVITY_METRICS = ["PR-AUC without dirb/wpscan", "macro-F1", "H/C precision (late stage)",
                       "H/C recall (late stage)", "incident recall (late)"]


def severity_rows():
    rows = []
    for run, folder in RUNS.items():
        for labels, sub in LABEL_DIRS.items():
            path = os.path.join(SEVERITY_DIR, folder, sub, "summary.json")
            if not os.path.exists(path):
                continue
            s = json.load(open(path, encoding="utf-8"))
            q = pd.read_csv(os.path.join(SEVERITY_DIR, folder, sub, "queue_budget.csv"))
            k = s["high_critical"]
            at_k = q[q["K"] == k].set_index("ranking")["late_stage_in_top"]
            rk = pd.read_csv(os.path.join(SEVERITY_DIR, folder, sub, "per_phase_ranking.csv")).set_index("phase")
            rows.append({
                "model": run, "scored on": labels,
                "ROC-AUC pooled": s["pooled_roc_auc"], "ROC-AUC env mean": s["env_roc_auc_mean"],
                "ROC-AUC env min": s["env_roc_auc_min"],
                "PR-AUC without dirb/wpscan": s["without_dirb_wpscan"]["pr_auc"],
                "macro-F1": s["macro_f1"], "macro-F1 95% CI": s["macro_f1_ci_env"],
                "High/Critical alerts": k,
                "H/C precision (late stage)": s["high_critical_precision_late"],
                "H/C recall (late stage)": s["late_stage_recall_high_critical"],
                "late-stage in top-K: model": at_k.get("run: tier then severity"),
                "late-stage in top-K: template prior": at_k.get("baseline: template prior (other envs)"),
                "late-stage in top-K: Wazuh level": at_k.get("baseline: Wazuh rule level"),
                "incident precision (late)": s["incidents_30min"]["flagged_precision_late"],
                "incident recall (late)": s["incidents_30min"]["late_incident_recall"],
                "incident precision, Wazuh same budget": s["incidents_30min"]["wazuh_same_budget_precision_late"],
                "queue items (dedup)": s["queue_dedup"]["items"],
                "item precision (late)": s["queue_dedup"]["item_precision_late"],
                "calibration gap mid-range raw": s["calibration"]["mid_range_abs_gap"],
                "calibration gap mid-range isotonic": s["calibration_isotonic_loeo"]["mid_range_abs_gap"],
                **{f"PR-AUC {p}": rk.loc[p, "pr_auc"] for p in rk.index if p not in ("dirb", "wpscan")},
            })
    return pd.DataFrame(rows)


def copy(src, name):
    if os.path.exists(src):
        shutil.copy(src, os.path.join(DEST, name))
        return pd.read_csv(src)
    return None


def md(df, cols=None, digits=3):
    if df is None or not len(df):
        return "_not available yet_\n"
    d = (df[cols] if cols else df).round(digits)
    cell = lambda v: "" if pd.isna(v) is True else (", ".join(f"{x:.{digits}f}" for x in v) if isinstance(v, (list, tuple))
                                                     else str(v))
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def main():
    os.makedirs(DEST, exist_ok=True)
    sev = severity_rows()
    sev.to_csv(os.path.join(DEST, "severity_runs.csv"), index=False)
    abl = copy(os.path.join(SEVERITY_DIR, "run_v2", "ablation.csv"), "ablation.csv")
    clu = copy(os.path.join(EVAL_DIR, "fair_comparison.csv"), "clustering.csv")
    cards = copy(os.path.join(RAG_DIR, "v2", "comparison.csv"), "cards.csv")
    lab = copy(os.path.join(OUT_DIR, "labels_refined", "refinement_report.csv"), "label_refinement.csv")

    main_cols = ["model", "scored on", "ROC-AUC env mean", "PR-AUC without dirb/wpscan", "macro-F1",
                 "H/C precision (late stage)", "H/C recall (late stage)", "late-stage in top-K: model",
                 "late-stage in top-K: template prior", "late-stage in top-K: Wazuh level",
                 "incident precision (late)", "incident recall (late)", "incident precision, Wazuh same budget"]
    main_sev = sev[sev["model"].isin(MAIN_RUNS) & sev["scored on"].isin(MAIN_LABELS)]
    sens = sev[sev["model"].isin(SENSITIVITY)].copy()
    sens_tables = []
    if len(sens):
        sens["trained with rule"] = sens["model"].map(SENSITIVITY)
        sens.to_csv(os.path.join(DEST, "label_rule_sensitivity.csv"), index=False)
        for metric in SENSITIVITY_METRICS:
            piv = sens.pivot(index="trained with rule", columns="scored on", values=metric)
            piv = piv.reindex([r for r in ["2x", "5x", "10x"] if r in piv.index])
            piv = piv[[c for c in LABEL_DIRS if c in piv.columns]].reset_index()
            piv = piv.rename(columns={"refined labels": "refined labels (5x rule)"})
            sens_tables += [f"**{metric}** (rows: rule used for training; columns: labels used for scoring)\n", md(piv)]
    phase_cols = ["model", "scored on"] + [c for c in sev.columns if c.startswith("PR-AUC ") and "without" not in c]
    text = ["# Research results\n",
            "All severity numbers are out-of-environment (leave-one-environment-out). Sources: "
            "`soc_outputs/severity/<run>/<evaluation dir>/`.\n",
            "## Severity: headline\n", md(main_sev, main_cols),
            "## Severity: rare-phase PR-AUC (phase vs benign)\n", md(main_sev, phase_cols),
            "## Severity: label-rule sensitivity (2x / 5x / 10x enrichment rule)\n",
            *(sens_tables or ["_not available yet_\n"]),
            "## Severity: feature ablation (original labels)\n", md(abl),
            "## Labels: alerts keeping their attack label (enrichment rule)\n",
            md(lab.pivot(index="phase", columns="ratio", values="kept").reset_index() if lab is not None else None),
            "## Clustering: fair comparison\n",
            md(clu, ["configuration", "clusters", "noise_templates", "silhouette_all_templates", "ari_alerts",
                     "v_measure_alerts", "ari_templates", "v_measure_templates"] if clu is not None else None),
            "## Analyst cards: automatic checks\n", md(cards)]
    with open(os.path.join(DEST, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(text))
    print(f"wrote {DEST}")
    print(main_sev[main_cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
