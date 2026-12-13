"""Runs the demo file through Upload & Analyze with the shipped models (works on a fresh clone).

Run:  python soc_pipeline/tests/test_demo.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import common  # noqa: E402,F401

import pandas as pd  # noqa: E402

from common import PROJECT_DIR  # noqa: E402
from upload import enrich, ingest, mapping, normalize, sessions  # noqa: E402

DEMO = os.path.join(PROJECT_DIR, "demo_upload")


def main():
    name = "demo_alerts.csv"
    with open(os.path.join(DEMO, name), "rb") as f:
        data = f.read()
    kind, err = ingest.validate(name, data)
    assert err is None and kind == "csv", err
    raw, _ = ingest.extract_csv(name, data)
    fields = {f: v["column"] for f, v in mapping.detect(raw).items()}
    sid = sessions.create(name)
    try:
        alerts, _, stats, _ = normalize.normalize(raw, fields, sid, enrich.resources()["aminer_categories"])
        sessions.write_parquet(sid, "normalized.parquet", alerts)
        res = enrich.analyze(sid)
    finally:
        sessions.delete(sid)
    tiers = res["tier"].value_counts().to_dict()
    print(stats)
    print("tiers:", tiers)
    assert (stats["extracted"], stats["normalized"], stats["invalid"], stats["duplicates"]) == (7472, 7460, 2, 10)
    assert tiers == {"medium": 6168, "low": 1250, "critical": 27, "high": 12, "not scored": 3}, tiers

    key = pd.read_csv(os.path.join(DEMO, "demo_alerts_answer_key.csv"), dtype=str).drop_duplicates("id")
    phase = alerts["alert_uid"].astype(str).map(key.set_index("id")["true_phase"]).fillna("made-up test row")
    print(pd.crosstab(phase.to_numpy(), res["tier"].to_numpy(), rownames=["true phase"], colnames=["tier"]))
    print("DEMO TEST PASSED")


if __name__ == "__main__":
    main()
