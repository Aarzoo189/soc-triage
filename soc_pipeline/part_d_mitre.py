"""Part D - MITRE ATT&CK mapping of alert templates and clusters.

Each of the 165 templates gets zero or more ATT&CK techniques from
mitre_curated_mapping.csv, an analyst-curated table keyed by Suricata signature
(for IDS alerts) or by alert title (everything else). Every row records its basis:
  wazuh_native           - the technique(s) Wazuh's own rule attached; kept unchanged
  curated                - chosen by an analyst from the alert's meaning, with a reason
  no_adversary_behaviour - routine or protocol events that indicate no technique
The script checks the table against the data and the ATT&CK release, derives each
technique's name and tactics from ATT&CK, and rolls the mapping up per cluster.

Run:  python part_d_mitre.py      (after part_c_cluster.py)
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import json
import os
import time

import numpy as np
import pandas as pd

from common import (ALERT_TEMPLATE_IDS, ALERTS_PARQUET, ATTACK_JSON, CLUSTER_MITRE_CSV,
                    CURATED_MAPPING_CSV, PART_D_REPORT, TEMPLATE_CLUSTERS_CSV,
                    TEMPLATE_MITRE_CSV)

BASES = {"wazuh_native", "curated", "no_adversary_behaviour"}
TOP_TECHNIQUES = 3


def load_attack(path):
    """Active techniques and tactics of the ATT&CK Enterprise release in `path`."""
    with open(path, encoding="utf-8") as f:
        bundle = json.load(f)
    tactics, techniques, release = {}, {}, None
    for o in bundle["objects"]:
        if o.get("revoked") or o.get("x_mitre_deprecated"):
            continue
        if o["type"] == "x-mitre-tactic":
            tactics[o["x_mitre_shortname"]] = o["name"]
        elif o["type"] == "x-mitre-matrix":
            release = o.get("modified")
        elif o["type"] == "attack-pattern":
            tid = next(r["external_id"] for r in o["external_references"]
                       if r.get("source_name") == "mitre-attack")
            techniques[tid] = {"name": o["name"],
                               "tactics": [p["phase_name"] for p in o.get("kill_chain_phases", [])]}
    return techniques, tactics, release


def native_ids_per_template(n_templates):
    """The Wazuh rule.mitre ids of each template ('' when none); must be constant per template."""
    native = pd.read_parquet(ALERTS_PARQUET, columns=["mitre_id"])["mitre_id"]
    native = native.fillna("").to_numpy()
    tids = np.load(ALERT_TEMPLATE_IDS)
    per_template = pd.Series(native).groupby(tids)
    assert (per_template.nunique() == 1).all(), "native MITRE ids vary inside a template"
    out = per_template.first().reindex(range(n_templates))
    assert out.notna().all()
    return out.to_numpy()


def split_ids(ids):
    return [t for t in ids.split("|") if t] if ids else []


def main():
    t0 = time.time()
    techniques, tactics, release = load_attack(ATTACK_JSON)
    print(f"ATT&CK Enterprise (matrix modified {release}): {len(techniques)} active techniques, "
          f"{len(tactics)} tactics")

    templates = pd.read_csv(TEMPLATE_CLUSTERS_CSV, keep_default_na=False)
    mapping = pd.read_csv(CURATED_MAPPING_CSV, keep_default_na=False, dtype=str)
    native = native_ids_per_template(len(templates))

    # ---- validate the curated table on its own
    assert set(mapping["key_type"]) <= {"title", "signature"}
    assert set(mapping["basis"]) <= BASES, f"unknown basis {set(mapping['basis']) - BASES}"
    assert not mapping.duplicated(["key_type", "key"]).any(), "duplicate keys in the curated table"
    for _, row in mapping.iterrows():
        ids = split_ids(row["technique_ids"])
        unknown = [t for t in ids if t not in techniques]
        assert not unknown, f"{row['key']}: {unknown} not active in this ATT&CK release"
        assert (row["basis"] == "no_adversary_behaviour") == (not ids), \
            f"{row['key']}: basis {row['basis']} with techniques '{row['technique_ids']}'"
        assert row["justification"].strip(), f"{row['key']}: missing justification"

    # ---- match every template to exactly one row: Suricata by signature, the rest by title
    by_signature = mapping[mapping["key_type"] == "signature"].set_index("key")
    by_title = mapping[mapping["key_type"] == "title"].set_index("key")
    rows, used = [], set()
    for i, t in templates.iterrows():
        key_type, key = ("signature", t["signature"]) if t["signature"] else ("title", t["title"])
        table = by_signature if key_type == "signature" else by_title
        assert key in table.index, f"template {i} ({key_type} '{key}') has no row in the curated table"
        m = table.loc[key]
        used.add((key_type, key))
        if native[i]:
            assert m["basis"] == "wazuh_native" and m["technique_ids"] == native[i], (
                f"template {i} '{t['title']}' has native {native[i]} but the table says "
                f"{m['basis']} '{m['technique_ids']}'")
        else:
            assert m["basis"] != "wazuh_native", f"template {i}: marked wazuh_native but has no native ids"
        ids = split_ids(m["technique_ids"])
        technique_tactics = sorted({tac for tid in ids for tac in techniques[tid]["tactics"]})
        rows.append({
            "template_id": t["template_id"], "cluster": t["cluster"], "n_alerts": t["n_alerts"],
            "title": t["title"], "signature": t["signature"], "detector_source": t["detector_source"],
            "basis": m["basis"], "technique_ids": "|".join(ids),
            "technique_names": "|".join(techniques[tid]["name"] for tid in ids),
            "tactics": "|".join(tactics[tac] for tac in technique_tactics),
            "justification": m["justification"], "analyst_note": m["analyst_note"],
        })
    unused = set(zip(mapping["key_type"], mapping["key"])) - used
    assert not unused, f"curated rows that match no template: {sorted(unused)}"

    out = pd.DataFrame(rows)
    out.to_csv(TEMPLATE_MITRE_CSV, index=False)
    n_alerts = int(out["n_alerts"].sum())

    # ---- coverage by basis
    coverage = (out.groupby("basis")
                   .agg(templates=("template_id", "size"), alerts=("n_alerts", "sum"))
                   .reindex(sorted(BASES)).fillna(0).astype(int))
    coverage["alert_share"] = coverage["alerts"] / n_alerts

    # ---- per-technique and per-tactic totals (an alert counts once per technique it maps to)
    tech_rows = [(tid, r["n_alerts"], r["template_id"]) for _, r in out.iterrows()
                 for tid in split_ids(r["technique_ids"])]
    tech_df = pd.DataFrame(tech_rows, columns=["technique_id", "alerts", "template_id"])
    technique_totals = (tech_df.groupby("technique_id")
                               .agg(alerts=("alerts", "sum"), templates=("template_id", "nunique"))
                               .sort_values("alerts", ascending=False))
    technique_totals["name"] = [techniques[t]["name"] for t in technique_totals.index]

    # ---- cluster profiles
    profiles = []
    for cluster, g in out.groupby("cluster"):
        size = int(g["n_alerts"].sum())
        mapped = g[g["technique_ids"] != ""]
        tech = {}
        for _, r in mapped.iterrows():
            for tid in split_ids(r["technique_ids"]):
                tech[tid] = tech.get(tid, 0) + int(r["n_alerts"])
        tac = {}
        for _, r in mapped.iterrows():
            for name in split_ids(r["tactics"]):
                tac[name] = tac.get(name, 0) + int(r["n_alerts"])
        top = sorted(tech.items(), key=lambda kv: -kv[1])[:TOP_TECHNIQUES]
        pct = lambda a: "<1%" if 0 < a / size < 0.005 else f"{a / size:.0%}"
        profiles.append({
            "cluster": "NOISE" if cluster == -1 else int(cluster),
            "templates": len(g), "alerts": size,
            "mapped_alert_share": round(mapped["n_alerts"].sum() / size, 4),
            "top_techniques": "; ".join(f"{t} {techniques[t]['name']} ({pct(a)})" for t, a in top),
            "tactics": "; ".join(f"{k} ({pct(v)})" for k, v in sorted(tac.items(), key=lambda kv: -kv[1])),
            "bases": "; ".join(f"{b} {n}" for b, n in g["basis"].value_counts().items()),
        })
    profile_df = pd.DataFrame(profiles).sort_values("alerts", ascending=False)
    profile_df.to_csv(CLUSTER_MITRE_CSV, index=False)

    report = {
        "attack_release_modified": release,
        "active_techniques": len(techniques),
        "templates": len(out), "alerts": n_alerts,
        "coverage_by_basis": coverage.reset_index().to_dict(orient="records"),
        "distinct_techniques_used": int(len(technique_totals)),
        "techniques": technique_totals.reset_index().to_dict(orient="records"),
        "clusters_with_any_mapping": int((profile_df["mapped_alert_share"] > 0).sum()),
    }
    with open(PART_D_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=int)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 90)
    print("\ncoverage by basis:")
    print(coverage.assign(alert_share=coverage["alert_share"].map("{:.1%}".format)).to_string())
    print(f"\n{len(technique_totals)} distinct techniques used:")
    print(technique_totals.assign(share=(technique_totals["alerts"] / n_alerts).map("{:.1%}".format))
          [["name", "templates", "alerts", "share"]].to_string())
    print("\ncluster profiles (largest 10):")
    print(profile_df.head(10)[["cluster", "alerts", "mapped_alert_share", "top_techniques"]].to_string(index=False))
    print(f"\nsaved {TEMPLATE_MITRE_CSV}, {CLUSTER_MITRE_CSV}, {PART_D_REPORT} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
