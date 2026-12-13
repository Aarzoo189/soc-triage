"""Part A - data preparation and validation.

Reads the 16 raw AIT-ADS alert files, drops exact duplicate records, normalises
Wazuh/Suricata and AMiner alerts onto one 40-field schema, joins the ground-truth
attack_phase labels and writes alerts_normalized_labeled.parquet.

Run:  python part_a_prepare.py
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import hashlib
import json
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from common import (ALERTS_PARQUET, DETECTORS, EXPECTED_RAW_TOTAL,
                    EXPECTED_SCENARIOS, LABELS_CSV, OUT_DIR, PART_A_REPORT,
                    RAW_DIR, assign_attack_phase)

BATCH_ROWS = 100_000
SYSTEM_METRIC_TYPES = {"MatchValueAverageChangeDetector", "ValueRangeDetector"}

STRING_COLS = [
    "alert_uid", "scenario", "detector_source", "timestamp_iso", "host_ip",
    "host_name", "predecoder_hostname", "component", "component_parent",
    "component_category", "title", "message", "raw_text", "rule_id",
    "mitre_technique", "mitre_tactic", "mitre_id", "srcip", "dstip",
    "rule_signature_id", "geo_city", "geo_country", "geo_region", "wazuh_groups",
    "aminer_affected_paths", "location", "extra_json", "invalid_reasons",
    "attack_phase",
]
FLOAT_COLS = ["timestamp_epoch", "geo_lat", "geo_lon", "confidence", "rule_frequency"]
INT_COLS = ["severity_level", "firedtimes"]
BOOL_COLS = ["is_dedup_summary", "has_native_mitre", "is_training_mode", "is_valid"]

COLUMNS = [
    "alert_uid", "scenario", "detector_source", "timestamp_epoch", "timestamp_iso",
    "host_ip", "host_name", "predecoder_hostname", "component", "component_parent",
    "component_category", "title", "message", "raw_text", "severity_level", "rule_id",
    "firedtimes", "rule_frequency", "is_dedup_summary", "mitre_technique",
    "mitre_tactic", "mitre_id", "has_native_mitre", "srcip", "dstip",
    "rule_signature_id", "geo_city", "geo_country", "geo_region", "geo_lat", "geo_lon",
    "wazuh_groups", "aminer_affected_paths", "confidence", "location",
    "is_training_mode", "extra_json", "is_valid", "invalid_reasons", "attack_phase",
]
assert len(COLUMNS) == 40 and set(COLUMNS) == set(STRING_COLS + FLOAT_COLS + INT_COLS + BOOL_COLS)

SCHEMA = pa.schema([
    (c, pa.string() if c in STRING_COLS else
        pa.float64() if c in FLOAT_COLS else
        pa.int64() if c in INT_COLS else pa.bool_())
    for c in COLUMNS
])


def discover_files():
    scenario_files = {}
    for fname in sorted(os.listdir(RAW_DIR)):
        m = re.match(r"([a-zA-Z]+)_(aminer|wazuh)\.json$", fname)
        if m:
            scenario, detector = m.groups()
            scenario_files.setdefault(scenario, {})[detector] = os.path.join(RAW_DIR, fname)
    assert set(scenario_files) == EXPECTED_SCENARIOS, (
        f"scenario mismatch: found {sorted(scenario_files)}")
    for scenario, by_detector in scenario_files.items():
        assert set(by_detector) == set(DETECTORS), f"{scenario}: found only {sorted(by_detector)}"
    return scenario_files


def parse_wazuh_timestamp(ts):
    """ISO-8601 -> epoch seconds, or None if the value cannot be parsed."""
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def normalize_wazuh_record(rec, scenario, line_no):
    rule = rec.get("rule") or {}
    agent = rec.get("agent") or {}
    decoder = rec.get("decoder") or {}
    data = rec.get("data") or {}
    geo = rec.get("GeoLocation") or {}
    geo_loc = geo.get("location") or {}
    predecoder = rec.get("predecoder") or {}
    mitre = rule.get("mitre") or {}
    alert_block = data.get("alert") or {}

    ts_raw = rec.get("@timestamp")
    rule_groups = rule.get("groups") or []
    # 'ids' is present on both Suricata pathways (fast.log and eve.json)
    is_ids = "ids" in rule_groups

    rule_signature_id = data.get("id")
    if not rule_signature_id and alert_block.get("signature_id"):
        rule_signature_id = (f"{alert_block.get('gid')}:{alert_block.get('signature_id')}:"
                             f"{alert_block.get('rev')}")

    raw_text = rec.get("full_log")
    if not raw_text and alert_block:
        parts = [alert_block.get("signature")]
        if data.get("src_ip") and data.get("dest_ip"):
            parts.append(f"{data.get('src_ip')}:{data.get('src_port')} -> "
                         f"{data.get('dest_ip')}:{data.get('dest_port')}")
        http = data.get("http")
        if http:
            parts.append(f"{http.get('http_method', '')} {http.get('url', '')} "
                         f"(host={http.get('hostname', '')})".strip())
        raw_text = " | ".join(p for p in parts if p) or None

    return {
        "alert_uid": rec.get("id") or f"{scenario}_wazuh_{line_no}",
        "scenario": scenario,
        "detector_source": "wazuh",
        "timestamp_epoch": parse_wazuh_timestamp(ts_raw),
        "timestamp_iso": ts_raw,
        "host_ip": agent.get("ip"),
        "host_name": agent.get("name"),
        "predecoder_hostname": predecoder.get("hostname"),
        "component": decoder.get("name"),
        "component_parent": decoder.get("parent"),
        "component_category": "ids_suricata" if is_ids else "wazuh_rule",
        "title": rule.get("description"),
        "message": None,
        "raw_text": raw_text,
        "severity_level": rule.get("level"),
        "rule_id": rule.get("id"),
        "firedtimes": rule.get("firedtimes"),
        "rule_frequency": rule.get("frequency"),
        "is_dedup_summary": "previous_output" in rec,
        "mitre_technique": "|".join(mitre.get("technique") or []) or None,
        "mitre_tactic": "|".join(mitre.get("tactic") or []) or None,
        "mitre_id": "|".join(mitre.get("id") or []) or None,
        "has_native_mitre": bool(mitre),
        "srcip": data.get("srcip") or data.get("src_ip"),
        "dstip": data.get("dstip") or data.get("dest_ip"),
        "rule_signature_id": rule_signature_id,
        "geo_city": geo.get("city_name"),
        "geo_country": geo.get("country_name"),
        "geo_region": geo.get("region_name"),
        "geo_lat": geo_loc.get("lat"),
        "geo_lon": geo_loc.get("lon"),
        "wazuh_groups": "|".join(rule_groups) or None,
        "aminer_affected_paths": None,
        "confidence": None,
        "location": rec.get("location"),
        "is_training_mode": False,
        "extra_json": json.dumps({"rule": rule, "data": data}, default=str),
        "is_valid": True,
        "invalid_reasons": None,
    }


def check_aminer_validity(rec):
    reasons = []
    ac = rec.get("AnalysisComponent")
    if not isinstance(ac, dict) or not ac.get("AnalysisComponentType"):
        reasons.append("missing_AnalysisComponentType")
    logdata = rec.get("LogData")
    if not isinstance(logdata, dict):
        reasons.append("missing_LogData")
    else:
        ts = logdata.get("Timestamps")
        if not isinstance(ts, list) or len(ts) == 0:
            reasons.append("missing_timestamp")
        if not logdata.get("RawLogData"):
            reasons.append("missing_raw_log")
    aminer_block = rec.get("AMiner")
    if not isinstance(aminer_block, dict) or not aminer_block.get("ID"):
        reasons.append("missing_host_id")
    return reasons


def normalize_aminer_record(rec, scenario, line_no):
    ac = rec.get("AnalysisComponent") or {}
    logdata = rec.get("LogData") or {}
    aminer_block = rec.get("AMiner") or {}
    count_data = rec.get("CountData") or {}
    freq_data = rec.get("FrequencyData") or {}

    ts_list = logdata.get("Timestamps") or []
    ts_epoch = ts_list[0] if ts_list else None

    raw_lines = logdata.get("RawLogData") or []
    component_type = ac.get("AnalysisComponentType")

    confidence = count_data.get("Confidence")
    if confidence is None:
        confidence = count_data.get("ConfidenceFactor")
    if confidence is None:
        confidence = freq_data.get("ConfidenceFactor")

    reasons = check_aminer_validity(rec)
    return {
        "alert_uid": f"{scenario}_aminer_{line_no}",
        "scenario": scenario,
        "detector_source": "aminer",
        "timestamp_epoch": ts_epoch,
        "timestamp_iso": (datetime.fromtimestamp(ts_epoch, tz=timezone.utc).isoformat()
                          if ts_epoch is not None else None),
        "host_ip": aminer_block.get("ID"),
        "host_name": None,
        "predecoder_hostname": None,
        "component": component_type,
        "component_parent": None,
        "component_category": ("system_metric" if component_type in SYSTEM_METRIC_TYPES
                               else "log_pattern"),
        "title": ac.get("AnalysisComponentName"),
        "message": ac.get("Message"),
        "raw_text": "\n".join(str(x) for x in raw_lines) if raw_lines else None,
        "severity_level": None,
        "rule_id": ac.get("AnalysisComponentIdentifier"),
        "firedtimes": None,
        "rule_frequency": freq_data.get("LogAtomValuesFrequency"),
        "is_dedup_summary": False,
        "mitre_technique": None,
        "mitre_tactic": None,
        "mitre_id": None,
        "has_native_mitre": False,
        "srcip": None,
        "dstip": None,
        "rule_signature_id": None,
        "geo_city": None,
        "geo_country": None,
        "geo_region": None,
        "geo_lat": None,
        "geo_lon": None,
        "wazuh_groups": None,
        "aminer_affected_paths": "|".join(ac.get("AffectedLogAtomPaths") or []) or None,
        "confidence": confidence,
        "location": (logdata.get("LogResources") or [None])[0],
        "is_training_mode": ac.get("TrainingMode") is True,
        "extra_json": json.dumps(ac, default=str),
        "is_valid": not reasons,
        "invalid_reasons": "|".join(reasons) or None,
    }


def rows_to_table(rows, starts, ends, attacks):
    ts = np.array([np.nan if r["timestamp_epoch"] is None else r["timestamp_epoch"]
                   for r in rows], dtype=np.float64)
    phases = assign_attack_phase(ts, starts, ends, attacks)
    arrays = []
    for field in SCHEMA:
        if field.name == "attack_phase":
            values = list(phases)
        else:
            values = [r[field.name] for r in rows]
        if field.name in STRING_COLS:
            # ids arrive as str from Wazuh and int from AMiner; store every one as text
            values = [None if v is None else str(v) for v in values]
        # numeric and bool columns are converted strictly: an unexpected type raises
        arrays.append(pa.array(values, type=field.type))
    return pa.Table.from_arrays(arrays, schema=SCHEMA)


def process_file(scenario, detector, path, writer, label_windows, stats, seen_uids):
    normalize_fn = normalize_wazuh_record if detector == "wazuh" else normalize_aminer_record
    starts, ends, attacks = label_windows
    seen_hashes = set()
    rows = []
    n_raw = n_dupes = n_written = 0

    def flush():
        nonlocal n_written
        table = rows_to_table(rows, starts, ends, attacks)
        writer.write_table(table)
        n_written += table.num_rows
        stats["attack_phase"].update(table.column("attack_phase").to_pylist())
        rows.clear()

    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            n_raw += 1
            digest = hashlib.md5(line.encode("utf-8")).digest()
            if digest in seen_hashes:
                n_dupes += 1
                continue
            seen_hashes.add(digest)

            row = normalize_fn(json.loads(line), scenario, line_no)
            assert row["alert_uid"] not in seen_uids, f"duplicate alert_uid {row['alert_uid']}"
            seen_uids.add(row["alert_uid"])

            stats["component_category"][row["component_category"]] += 1
            if row["timestamp_epoch"] is None:
                stats["missing_timestamp"][f"{scenario}_{detector}"] += 1
            if not row["is_valid"]:
                stats["invalid"][f"{scenario}_{detector}"] += 1
            if row["is_training_mode"]:
                stats["training_mode"][scenario] += 1

            rows.append(row)
            if len(rows) >= BATCH_ROWS:
                flush()
    if rows:
        flush()
    return n_raw, n_dupes, n_written


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    scenario_files = discover_files()

    labels = pd.read_csv(LABELS_CSV)
    assert set(labels["scenario"]) == EXPECTED_SCENARIOS, "labels.csv scenarios do not match the raw files"
    assert (labels["end"] >= labels["start"]).all(), "labels.csv has a window that ends before it starts"

    stats = {k: Counter() for k in ("attack_phase", "component_category", "missing_timestamp",
                                    "invalid", "training_mode")}
    seen_uids = set()
    per_file = []
    t0 = time.time()

    tmp_path = ALERTS_PARQUET + ".tmp"
    with pq.ParquetWriter(tmp_path, SCHEMA, compression="zstd") as writer:
        for scenario in sorted(scenario_files):
            sub = labels[labels["scenario"] == scenario]
            label_windows = (sub["start"].to_numpy(dtype=np.float64),
                             sub["end"].to_numpy(dtype=np.float64),
                             sub["attack"].to_numpy(dtype=object))
            for detector in DETECTORS:
                path = scenario_files[scenario][detector]
                n_raw, n_dupes, n_written = process_file(
                    scenario, detector, path, writer, label_windows, stats, seen_uids)
                assert n_written == n_raw - n_dupes
                per_file.append({"scenario": scenario, "detector": detector, "raw": n_raw,
                                 "exact_duplicates": n_dupes, "written": n_written})
                print(f"{scenario:16s} {detector:7s} raw={n_raw:>8,}  dupes={n_dupes:>4,}  "
                      f"written={n_written:>8,}  ({time.time() - t0:.0f}s)")

    raw_total = sum(p["raw"] for p in per_file)
    dupes_total = sum(p["exact_duplicates"] for p in per_file)
    written_total = sum(p["written"] for p in per_file)

    assert raw_total == EXPECTED_RAW_TOTAL, f"raw total {raw_total:,} != published {EXPECTED_RAW_TOTAL:,}"
    assert written_total == raw_total - dupes_total == len(seen_uids)
    assert pq.ParquetFile(tmp_path).metadata.num_rows == written_total
    os.replace(tmp_path, ALERTS_PARQUET)

    report = {
        "raw_total": raw_total,
        "exact_duplicates_dropped": dupes_total,
        "rows_written": written_total,
        "columns": len(COLUMNS),
        "per_file": per_file,
        "attack_phase": dict(stats["attack_phase"].most_common()),
        "component_category": dict(stats["component_category"].most_common()),
        "missing_timestamp_rows": dict(stats["missing_timestamp"]),
        "aminer_invalid_rows": dict(stats["invalid"]),
        "aminer_training_mode_rows": dict(stats["training_mode"]),
    }
    with open(PART_A_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nraw={raw_total:,}  exact dupes dropped={dupes_total:,}  written={written_total:,} "
          f"x {len(COLUMNS)} columns")
    print("rows with no usable timestamp (labelled 'unknown'):",
          sum(stats["missing_timestamp"].values()))
    print("attack_phase:", dict(stats["attack_phase"].most_common()))
    print(f"saved {ALERTS_PARQUET} ({os.path.getsize(ALERTS_PARQUET) / 1e6:.0f} MB) "
          f"and {PART_A_REPORT} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
