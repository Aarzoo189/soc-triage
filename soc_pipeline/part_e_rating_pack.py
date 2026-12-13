"""Part E - blinded multi-rater evaluation of analyst cards.

  python part_e_rating_pack.py make     builds soc_outputs/rag/rating_pack/ for the raters
  python part_e_rating_pack.py score    reads the raters' filled sheets and computes results

make: for every group, the v1 card and the v2 primary card are shuffled into one list with
neutral ids (C01..C68), so raters cannot tell which prompt wrote a card. Each rater gets a
copy of ratings_TEMPLATE.csv; facts.md lists the facts each card was written from;
key.csv (kept away from the raters) maps ids to conditions.

score: every rater saves their sheet as ratings_<name>.csv in the same folder. For each
criterion it reports, per condition, the share of cards at the best level, the mean ordinal
score, and the agreement between raters: Cohen's kappa (linear weights) for each pair and
Fleiss' kappa over all raters. Paired comparison v1 vs v2 uses the sign test over groups.
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import glob
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from common import RAG_DIR, SEED

PACK = os.path.join(RAG_DIR, "rating_pack")
CONDITIONS = {"v1 mistral:7b": "cards_v1_mistral_7b.json", "v2 mistral:7b": "cards_v2_mistral_7b.json"}
CRITERIA = {  # ordinal levels, best first
    "factual_accuracy": ["correct", "minor error", "major error"],
    "attack_interpretation": ["correct", "partly", "wrong"],
    "triage_usefulness": ["useful", "partly useful", "not useful"],
    "benign_causes": ["plausible", "partly", "implausible"],
}
INSTRUCTIONS = """# Analyst card rating: instructions

You will rate {n} analyst cards. Each card was written by a local language model from the
facts listed for its group in facts.md. Cards appear in random order; do not try to guess
which method wrote a card.

1. Copy ratings_TEMPLATE.csv to ratings_<your name>.csv and fill in only that copy.
2. For each card id, read the card (cards.md) and the facts of its group (facts.md, same group id).
3. Choose one level per criterion, typed exactly as listed:

| Criterion | Question | Levels |
|---|---|---|
| factual_accuracy | Does every statement agree with the facts? | correct / minor error / major error |
| attack_interpretation | Are the mapped techniques named and explained sensibly, with none added? | correct / partly / wrong |
| triage_usefulness | Could an analyst act on the steps, and are they specific to these alerts? | useful / partly useful / not useful |
| benign_causes | Are the benign explanations plausible? | plausible / partly / implausible |

A minor error is an imprecise or slightly overstated phrase; a major error is a wrong fact or
conclusion that could mislead an analyst. Write the specific problem in the notes column.
Rate on your own; do not discuss cards with other raters until everyone has finished.
"""


def make():
    os.makedirs(PACK, exist_ok=True)
    v2_dir = os.path.join(RAG_DIR, "v2")
    items = []
    facts = {}
    for cond, fname in CONDITIONS.items():
        with open(os.path.join(v2_dir, fname), encoding="utf-8") as f:
            for c in json.load(f):
                items.append({"condition": cond, "group": c["cluster"], "card": c["card"]})
                facts[c["cluster"]] = c["context"]
    rng = np.random.RandomState(SEED)
    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it["id"] = f"C{i:02d}"
    groups = {g: f"G{j:02d}" for j, g in enumerate(sorted(facts), 1)}

    with open(os.path.join(PACK, "cards.md"), "w", encoding="utf-8") as f:
        for it in items:
            c = it["card"]
            f.write(f"## {it['id']} (facts: group {groups[it['group']]})\n\n**{c.get('title', '')}**\n\n"
                    f"{c.get('summary', '')}\n\n**ATT&CK interpretation.** {c.get('attack_interpretation', '')}\n\n"
                    "**Triage steps.**\n\n" + "\n".join(f"{k}. {s}" for k, s in enumerate(c.get("triage_steps", []), 1))
                    + f"\n\n**Benign explanations.** {c.get('benign_explanations', '')}\n\n---\n\n")
    with open(os.path.join(PACK, "facts.md"), "w", encoding="utf-8") as f:
        for g, gid in sorted(groups.items(), key=lambda x: x[1]):
            f.write(f"## Group {gid}\n\n```\n{facts[g]}\n```\n\n")
    pd.DataFrame({"card_id": [it["id"] for it in items], "group": [groups[it["group"]] for it in items],
                  **{c: "" for c in CRITERIA}, "notes": ""}).to_csv(os.path.join(PACK, "ratings_TEMPLATE.csv"), index=False)
    pd.DataFrame({"card_id": [it["id"] for it in items], "group": [it["group"] for it in items],
                  "condition": [it["condition"] for it in items]}).to_csv(os.path.join(PACK, "key.csv"), index=False)
    with open(os.path.join(PACK, "INSTRUCTIONS.md"), "w", encoding="utf-8") as f:
        f.write(INSTRUCTIONS.format(n=len(items)))
    print(f"{len(items)} cards for {len(groups)} groups -> {PACK} (give raters everything except key.csv)")


def weighted_kappa(a, b, k):
    """Cohen's kappa with linear weights for ordinal codes 0..k-1."""
    o = np.zeros((k, k))
    for x, y in zip(a, b):
        o[x, y] += 1
    o /= o.sum()
    e = np.outer(o.sum(axis=1), o.sum(axis=0))
    w = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1)
    return 1 - (w * o).sum() / (w * e).sum() if (w * e).sum() else np.nan


def fleiss_kappa(codes, k):
    """codes: items x raters, ordinal codes 0..k-1 (nominal Fleiss' kappa)."""
    counts = np.stack([(codes == j).sum(axis=1) for j in range(k)], axis=1)
    n = codes.shape[1]
    p_j = counts.sum(axis=0) / counts.sum()
    p_i = ((counts * (counts - 1)).sum(axis=1)) / (n * (n - 1))
    pe = (p_j ** 2).sum()
    return (p_i.mean() - pe) / (1 - pe) if pe < 1 else np.nan


def score():
    key = pd.read_csv(os.path.join(PACK, "key.csv"))
    files = sorted(glob.glob(os.path.join(PACK, "ratings_*.csv")))
    files = [f for f in files if not f.endswith("ratings_TEMPLATE.csv")]
    if not files:
        raise SystemExit("no filled sheets (ratings_<name>.csv) found in " + PACK)
    sheets = {os.path.basename(f)[8:-4]: pd.read_csv(f, keep_default_na=False) for f in files}
    rows, agree = [], []
    for crit, levels in CRITERIA.items():
        codes = {}
        for name, s in sheets.items():
            v = s.set_index("card_id")[crit].str.strip().str.lower()
            bad = v[~v.isin(levels)]
            if len(bad):
                raise SystemExit(f"{name}: unknown levels for {crit} on {list(bad.index)[:5]}")
            codes[name] = v.map({lvl: i for i, lvl in enumerate(levels)}).reindex(key["card_id"]).to_numpy()
        mat = np.column_stack(list(codes.values()))
        for cond in key["condition"].unique():
            m = (key["condition"] == cond).to_numpy()
            rows.append({"criterion": crit, "condition": cond, "cards": int(m.sum()),
                         "share_best_level": float((mat[m] == 0).mean()), "mean_code (0=best)": float(mat[m].mean())})
        # paired v1 vs v2 per group, on the raters' mean code (sign test)
        per = pd.DataFrame({"group": key["group"], "cond": key["condition"], "score": mat.mean(axis=1)}).pivot(
            index="group", columns="cond", values="score")
        if per.shape[1] == 2:
            diff = (per.iloc[:, 0] - per.iloc[:, 1]).to_numpy()
            better, worse = int((diff > 0).sum()), int((diff < 0).sum())
            p = binomtest(better, better + worse).pvalue if better + worse else np.nan
            agree.append({"criterion": crit, "measure": f"sign test {per.columns[1]} better than {per.columns[0]}",
                          "value": f"{better} better, {worse} worse, p={p:.3f}"})
        for a, b in itertools.combinations(codes, 2):
            agree.append({"criterion": crit, "measure": f"Cohen kappa (linear) {a} vs {b}",
                          "value": round(weighted_kappa(codes[a], codes[b], len(levels)), 3)})
        if len(codes) >= 3:
            agree.append({"criterion": crit, "measure": "Fleiss kappa (all raters)",
                          "value": round(fleiss_kappa(mat, len(levels)), 3)})
    res, ag = pd.DataFrame(rows), pd.DataFrame(agree)
    res.to_csv(os.path.join(PACK, "results.csv"), index=False)
    ag.to_csv(os.path.join(PACK, "agreement.csv"), index=False)
    print(res.round(3).to_string(index=False))
    print(ag.to_string(index=False))


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "make"]()
