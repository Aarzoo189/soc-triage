"""Checks the LLM parts of Upload & Analyze on the Wazuh test export (needs Ollama running).

Creates a session, analyses it, writes the PDF report, generates summaries for the
top group and for the unknown-template group (which holds a prompt-injection alert),
asks one question, prints everything and deletes the session.

Run:  python tests/test_upload_llm.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import common  # noqa: E402,F401

import json  # noqa: E402
import time  # noqa: E402

from common import OUT_DIR  # noqa: E402
from upload import ask, cards, enrich, ingest, mapping, normalize, report, sessions  # noqa: E402

TEST_DIR = os.path.join(OUT_DIR, "test_uploads")


def main():
    name = "wazuh_export.csv"
    with open(os.path.join(TEST_DIR, name), "rb") as f:
        data = f.read()
    raw, info = ingest.extract_csv(name, data)
    m = {f: v["column"] for f, v in mapping.detect(raw).items()}
    sid = sessions.create(name)
    try:
        alerts, invalid, stats, warnings = normalize.normalize(raw, m, sid, enrich.resources()["aminer_categories"])
        sessions.write_parquet(sid, "normalized.parquet", alerts)
        meta = sessions.update_meta(sid, files=[{"name": name, "kind": "csv", "size": len(data), "records": len(raw)}],
                                    stats=stats, warnings=warnings, analyzed="test")
        res = enrich.analyze(sid)
        enrich.cluster_unknowns(sid)
        res = sessions.read_parquet(sid, "results.parquet")

        pdf = report.build(meta, res, alerts, {})
        print(f"PDF report without summaries: {len(pdf):,} bytes")

        ranked = cards.rank_groups(res)
        print(ranked.head(6).to_string())
        keys = [ranked.index[0]] + [k for k in res["group"].unique() if k.startswith("U") or k == "unassigned"][:1]
        t = time.time()
        out = cards.generate(sid, res, alerts, keys, lambda i, n, k: print(f"  summary {i + 1}/{n}: {k}"))
        print(f"summaries in {time.time() - t:.0f}s")
        for k in keys:
            c = out[k]
            print(f"\n=== {enrich.group_label(k, out)} [{c['grounding_status']}]")
            print(json.dumps(c["card"], indent=1)[:1500])
            print("evidence:", c["evidence"])

        pdf = report.build(meta, res, alerts, out)
        with open(os.path.join(TEST_DIR, "test_report.pdf"), "wb") as f:
            f.write(pdf)
        print(f"\nPDF report with summaries: {len(pdf):,} bytes -> test_uploads/test_report.pdf")

        t = time.time()
        r = ask.answer("Which source IP generated the most critical alerts, and what evidence supports it?", res, alerts)
        print(f"\nASK ({time.time() - t:.0f}s) keywords={r['keywords']} matched={len(r['matched_uids'])} "
              f"unsupported={r['unsupported']}\n{r['answer']}")
    finally:
        sessions.delete(sid)


if __name__ == "__main__":
    main()
