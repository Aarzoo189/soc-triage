"""End-to-end checks for Upload & Analyze (run after tests/make_test_uploads.py).

  * validation rejects disguised and binary files
  * the Wazuh-style CSV, the Part A-schema CSV and the PDF table are extracted and mapped
  * duplicates are counted, made-up alerts become unknown templates
  * for real alerts, the upload path gives exactly the same predictions as score_new_alerts.score
  * a narrative PDF gives no records
  * research outputs are byte-for-byte unchanged afterwards

Run:  python tests/test_upload.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import common  # noqa: E402,F401

import hashlib  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import OUT_DIR  # noqa: E402
from upload import enrich, ingest, mapping, normalize, sessions  # noqa: E402

TEST_DIR = os.path.join(OUT_DIR, "test_uploads")
SKIP = ("uploads", "test_uploads")


def research_hashes():
    out = {}
    for root, dirs, files in os.walk(OUT_DIR):
        dirs[:] = [d for d in dirs if d not in SKIP]
        for f in files:
            p = os.path.join(root, f)
            with open(p, "rb") as fh:
                out[os.path.relpath(p, OUT_DIR)] = hashlib.md5(fh.read()).hexdigest()
    return out


def read(name):
    with open(os.path.join(TEST_DIR, name), "rb") as f:
        return f.read()


def run_upload(name, expect_fields):
    data = read(name)
    kind, err = ingest.validate(name, data)
    assert err is None, err
    raw, info = (ingest.extract_csv if kind == "csv" else ingest.extract_pdf)(name, data)
    found = mapping.detect(raw)
    m = {f: v["column"] for f, v in found.items()}
    missing = set(expect_fields) - set(m)
    assert not missing, f"{name}: fields not detected: {missing} (found {m})"
    sid = sessions.create(name)
    alerts, invalid, stats, warnings = normalize.normalize(raw, m, sid, enrich.resources()["aminer_categories"])
    sessions.write_parquet(sid, "normalized.parquet", alerts)
    t = time.time()
    res = enrich.analyze(sid)
    print(f"  {name}: {info.get('rows', len(raw)):,} rows, {stats}, analysed in {time.time() - t:.1f}s")
    for w in warnings:
        print(f"    warning: {w}")
    return sid, alerts, res, stats


def main():
    before = research_hashes()
    created = []
    try:
        # ---- validation
        csv_bytes = read("wazuh_export.csv")
        assert ingest.validate("a.pdf", csv_bytes)[1], "CSV named .pdf must be rejected"
        assert ingest.validate("a.csv", read("narrative.pdf"))[1], "PDF named .csv must be rejected"
        assert ingest.validate("a.csv", b"MZ\x90\x00binary")[1], "executable must be rejected"
        assert ingest.validate("a.exe", b"x,y\n1,2")[1], "unknown extension must be rejected"
        assert ingest.validate("a.csv", b"")[1], "empty file must be rejected"
        print("validation: ok")

        # ---- Wazuh-style CSV
        sid, alerts, res, stats = run_upload("wazuh_export.csv", ["alert_uid", "timestamp", "title", "srcip", "dstip",
                                                                   "host_ip", "severity_level", "raw_text",
                                                                   "rule_signature_id", "wazuh_groups", "mitre_id"])
        created.append(sid)
        assert stats["duplicates"] == 25 and stats["normalized"] == 8006, stats
        fake = res["alert_uid"].str.startswith("fake-")
        assert not res.loc[fake, "known_template"].any(), "made-up alerts must be unknown templates"
        assert (res.loc[fake, "basis"] == "unknown").all(), "unknown templates must not get an ATT&CK mapping"
        known_share = res.loc[~fake, "known_template"].mean()
        print(f"  real alerts matched to a known template: {known_share:.1%}")
        assert known_share > 0.99

        # same predictions as the existing scoring script on the same real alerts
        from score_new_alerts import score
        ref = pd.read_parquet(os.path.join(TEST_DIR, "reference_slice.parquet"))
        ref["scenario"] = sid
        expected = score(ref, enrich.resources()["bundle"]).set_index("alert_uid")
        got = res[~fake].set_index("alert_uid").loc[expected.index]
        known = expected["known_template"].to_numpy()
        assert np.allclose(got["p_attack"].to_numpy()[known], expected["p_attack"].to_numpy()[known]), "p_attack differs"
        assert (got["tier"].to_numpy()[known] == expected["tier"].to_numpy()[known]).all(), "tier differs"
        print(f"  identical to score_new_alerts.score for {known.sum():,} known-template alerts; "
              f"tiers {got['tier'].value_counts().to_dict()}")
        print("  made-up alerts:")
        print(res.loc[fake, ["alert_uid", "group", "cluster_source", "basis", "tier", "reliability"]].to_string(index=False))

        n_tpl, n_groups = enrich.cluster_unknowns(sid)
        print(f"  upload clustering: {n_tpl} unknown templates in {n_groups} upload groups")

        # ---- Part A-schema CSV (';'-separated) gives the same results for the same alerts
        sid2, _, res2, _ = run_upload("part_a_schema.csv", ["alert_uid", "timestamp", "title", "srcip", "severity_level"])
        created.append(sid2)
        a = res2.set_index("alert_uid").loc[expected.index]
        assert (a["tier"].to_numpy() == got["tier"].to_numpy()).all(), "Part A-schema CSV gave different tiers"
        print("  Part A-schema CSV: same tiers as the Wazuh export")

        # ---- PDFs
        sid3, alerts3, res3, stats3 = run_upload("alerts_table.pdf", ["timestamp", "title", "srcip"])
        created.append(sid3)
        # the 5-column table repeats rows that differed only in fields it leaves out: counted as duplicates
        assert stats3["extracted"] == 60 and stats3["normalized"] + stats3["duplicates"] == 60, stats3
        print(f"  PDF table: known templates {res3['known_template'].mean():.0%}")
        raw, info = ingest.extract_pdf("narrative.pdf", read("narrative.pdf"))
        assert raw is None and info["extraction"] == "none"
        print(f"  narrative PDF: {info['message'][:80]}...")
    finally:
        for s in created:
            sessions.delete(s)
    after = research_hashes()
    changed = [k for k in before if before[k] != after.get(k)]
    assert not changed, f"research outputs changed: {changed}"
    print(f"research outputs unchanged ({len(before)} files checked); test sessions deleted")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
