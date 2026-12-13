"""Part A addendum - evidence-based refinement of the time-window attack labels.

AIT-ADS labels an alert with an attack phase when its time falls inside that phase's window,
whatever produced it. Background alert types that fire all the time (routine mail logins,
TLS errors) therefore pick up attack labels just by occurring during an attack. This script
keeps an attack label only where the data shows the alert type is tied to the attack:

  enrichment(template, phase, env) = rate of the template inside the phase's windows
                                     / rate of the template in that environment's attack-free time
  (rates = alerts per hour; attack-free time = the environment's span minus all attack windows)

An alert keeps its attack label if enrichment >= RATIO (default 5) or the template never occurs
in attack-free time; otherwise it is relabelled "background" (treated as benign). Ratios 2 and 10
are written too, for sensitivity analysis. The original labels are never changed: results are
reported on both. No model output is used, only alert times, templates and the label windows.

Writes soc_outputs/labels_refined/refined_labels.parquet (one row per alert, same order as the
Part A table) and refinement_report.csv (per phase: alerts kept and relabelled at each ratio).

Run:  python part_a_label_refinement.py
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import os

import numpy as np
import pandas as pd

from common import ALERT_TEMPLATE_IDS, ALERTS_PARQUET, LABELS_CSV, OUT_DIR
from part_f_severity import canonical_phase

OUT = os.path.join(OUT_DIR, "labels_refined")
RATIOS = (2, 5, 10)
DEFAULT_RATIO = 5


def union_hours(intervals):
    total, end = 0.0, -np.inf
    for s, e in sorted(intervals):
        if e <= end:
            continue
        total += e - max(s, end)
        end = e
    return total / 3600


def main():
    os.makedirs(OUT, exist_ok=True)
    a = pd.read_parquet(ALERTS_PARQUET, columns=["scenario", "timestamp_epoch", "attack_phase"])
    a["template"] = np.load(ALERT_TEMPLATE_IDS)
    a["phase"] = a["attack_phase"].map(canonical_phase)
    labels = pd.read_csv(LABELS_CSV)

    enrich = np.full(len(a), np.nan)
    for env, g in a.groupby("scenario"):
        w = labels[labels["scenario"] == env]
        span = (g["timestamp_epoch"].max() - g["timestamp_epoch"].min()) / 3600
        quiet_hours = max(span - union_hours(zip(w["start"], w["end"])), 1e-9)
        quiet_rate = g[g["phase"] == "benign"].groupby("template").size() / quiet_hours
        for phase, gp in g[g["phase"] != "benign"].groupby("phase"):
            win = w[w["attack"] == phase]
            hours = max(union_hours(zip(win["start"], win["end"])), 1e-9) if len(win) else np.nan
            in_rate = gp.groupby("template").size() / hours
            ratio = in_rate / quiet_rate.reindex(in_rate.index).replace(0, np.nan)
            ratio = ratio.fillna(np.inf)  # never seen in attack-free time
            enrich[gp.index] = gp["template"].map(ratio).to_numpy()

    out = pd.DataFrame({"attack_phase_original": a["phase"], "enrichment": enrich})
    rows = []
    for r in RATIOS:
        col = f"phase_refined_x{r}"
        keep = (a["phase"] == "benign") | (out["enrichment"] >= r)
        out[col] = np.where(keep, a["phase"], "benign")
        for phase in sorted(a["phase"].unique()):
            if phase == "benign":
                continue
            m = a["phase"] == phase
            rows.append({"ratio": r, "phase": phase, "alerts": int(m.sum()), "kept": int((m & keep).sum()),
                         "relabelled_background": int((m & ~keep).sum()), "kept_share": float((m & keep).mean() / m.mean())})
    out["phase_refined"] = out[f"phase_refined_x{DEFAULT_RATIO}"]
    out.to_parquet(os.path.join(OUT, "refined_labels.parquet"), index=False)
    rep = pd.DataFrame(rows)
    rep.to_csv(os.path.join(OUT, "refinement_report.csv"), index=False)
    pd.set_option("display.width", 200)
    print(rep.pivot(index="phase", columns="ratio", values="kept").assign(alerts=rep.groupby("phase").alerts.first())
          .to_string())


if __name__ == "__main__":
    main()
