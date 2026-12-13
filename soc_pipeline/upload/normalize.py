"""Normalise extracted records onto the Part A schema (part_a_prepare.COLUMNS, same types).

Only values present in the upload are used. Fields the upload does not provide stay
missing (no defaults are invented), with three derivations that follow Part A's own
rules and are reported as warnings:
  * component_category for Wazuh alerts: ids_suricata if the rule groups contain "ids"
    (as part_a_prepare does), otherwise wazuh_rule;
  * detector_source: "aminer" for titles starting "AMiner:", "wazuh" for Wazuh-shaped exports;
  * title from the raw log (numbers and IPs masked) when no title column exists.
"""

import ast
import hashlib
import json
import re

import numpy as np
import pandas as pd

from part_a_prepare import BOOL_COLS, COLUMNS, FLOAT_COLS, INT_COLS
from upload.config import RAW_CHARS
from upload.ingest import IP_RE, PROVENANCE

EMPTY = {"", "nan", "none", "null", "-", "n/a", "na"}
LIST_FIELDS = ("wazuh_groups", "mitre_technique", "mitre_tactic", "mitre_id")
WAZUH_HINTS = ("rulelevel", "ruleid", "rulegroups", "ruledescription", "agentip", "agentname", "fulllog")


def _clean(series):
    s = series.astype(str).str.strip()
    return s.where(~s.str.lower().isin(EMPTY))


def _as_list(series):
    """'a|b', 'a, b', 'a; b' or "['a', 'b']" -> 'a|b'."""
    def one(v):
        if not isinstance(v, str):
            return None
        if v.startswith("[") and v.endswith("]"):
            try:
                items = ast.literal_eval(v)
                return "|".join(str(x).strip() for x in items if str(x).strip()) or None
            except (ValueError, SyntaxError):
                pass
        return "|".join(p.strip() for p in re.split(r"[|;,]", v) if p.strip()) or None
    return series.map(one)


def _timestamps(series):
    s = _clean(series)
    numeric = pd.to_numeric(s, errors="coerce")
    if numeric.notna().sum() >= 0.9 * s.notna().sum() and s.notna().any():
        epoch = numeric.where(numeric < 1e11, numeric / 1000.0)  # milliseconds -> seconds
        return epoch.astype(float), s
    parsed = pd.to_datetime(s, errors="coerce", utc=True, format="mixed")
    epoch = (parsed - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    return epoch.astype(float), s


def _bool(series):
    s = _clean(series).str.lower()
    return s.map({"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False})


def derive_title(raw):
    t = IP_RE.sub("<ip>", raw)
    t = re.sub(r"\b\d+\b", "<n>", t)
    return re.sub(r"\s+", " ", t).strip()[:160]


def normalize(raw, mapping, session_id, known_categories, id_prefix="U"):
    """raw: extracted records (strings) with source_file/source_ref columns.
    mapping: {part A field or 'timestamp': column name}.
    known_categories: {title: component_category} from the Part B templates (AMiner titles).
    Returns (alerts in the Part A schema + provenance, invalid records, stats, warnings)."""
    n_in = len(raw)
    source_cols = [c for c in raw.columns if c not in PROVENANCE]
    dup = raw.duplicated(subset=source_cols, keep="first")
    data = raw[~dup].reset_index(drop=True)
    warnings = []

    out = pd.DataFrame(index=data.index, columns=COLUMNS, dtype=object)
    for field, col in mapping.items():
        if not col or field == "timestamp" or col not in data.columns:
            continue
        out[field] = _clean(data[col])
    for f in LIST_FIELDS:
        out[f] = _as_list(out[f])

    if mapping.get("timestamp"):
        out["timestamp_epoch"], out["timestamp_iso"] = _timestamps(data[mapping["timestamp"]])
        bad = int((out["timestamp_epoch"].isna() & out["timestamp_iso"].notna()).sum())
        if bad:
            warnings.append(f"{bad:,} timestamps could not be parsed; those alerts are kept but not scored.")

    if mapping.get("severity_level"):
        level = pd.to_numeric(out["severity_level"], errors="coerce")
        not_level = int((out["severity_level"].notna() & ~level.between(0, 15)).sum())
        if not_level:
            warnings.append(f"{not_level:,} severity values are not Wazuh rule levels (integers 0-15) and were left "
                            "missing rather than converted.")
        out["severity_level"] = level.where(level.between(0, 15)).round()

    # raw log: the mapped column, else the whole original record as JSON (the evidence is kept either way)
    record_json = data[source_cols].apply(lambda r: json.dumps({k: v for k, v in r.items() if v != ""},
                                                               ensure_ascii=False), axis=1)
    out["extra_json"] = record_json.str[:RAW_CHARS]
    if not mapping.get("raw_text"):
        out["raw_text"] = record_json
    out["raw_text"] = out["raw_text"].str[:RAW_CHARS]

    if not mapping.get("title") and out["raw_text"].notna().any():
        out["title"] = out["raw_text"].map(lambda v: derive_title(v) if isinstance(v, str) else None)
        warnings.append("No title column: titles were derived from the raw log with numbers and IPs masked, so "
                        "these alerts will rarely match a known template.")

    detector = out["detector_source"].str.lower()
    detector = detector.replace({"ossec": "wazuh", "wazuh-manager": "wazuh"})
    wazuh_shaped = any(re.sub(r"[^a-z0-9]", "", c.lower()) in WAZUH_HINTS for c in source_cols)
    derived_detector = pd.Series(np.where(out["title"].fillna("").str.startswith("AMiner:"), "aminer",
                                          "wazuh" if wazuh_shaped else None), index=out.index)
    filled = detector.isna() & derived_detector.notna()
    if filled.any() and not mapping.get("detector_source"):
        warnings.append(f"Detector derived for {int(filled.sum()):,} alerts (AMiner title prefix or Wazuh-shaped columns).")
    out["detector_source"] = detector.where(detector.notna(), derived_detector)
    unknown_det = int((~out["detector_source"].isin(["wazuh", "aminer"])).sum())
    if unknown_det:
        warnings.append(f"{unknown_det:,} alerts have no Wazuh or AMiner detector in the file. Where the alert type "
                        "is recognised, the detector is taken from the known type during analysis; the rest are "
                        "scored with reduced reliability (the model was trained only on Wazuh and AMiner).")

    if not mapping.get("component_category"):
        groups = out["wazuh_groups"].fillna("").str.split("|")
        wazuh = out["detector_source"] == "wazuh"
        out.loc[wazuh, "component_category"] = np.where(groups[wazuh].map(lambda g: "ids" in g),
                                                        "ids_suricata", "wazuh_rule")
        aminer = out["detector_source"] == "aminer"
        out.loc[aminer, "component_category"] = out.loc[aminer, "title"].map(known_categories)

    for f in ("is_dedup_summary", "is_training_mode"):
        out[f] = _bool(out[f]) if mapping.get(f) else None
    out["has_native_mitre"] = out["mitre_technique"].notna() | out["mitre_id"].notna()

    ids = out["alert_uid"]
    if ids.isna().any() or ids.duplicated().any():
        if mapping.get("alert_uid"):
            warnings.append("The alert ID column is missing or repeated on some rows; those rows got generated IDs.")
        generated = pd.Series([f"{id_prefix}{i + 1:06d}" for i in range(len(out))], index=out.index)
        ids = ids.where(ids.notna() & ~ids.duplicated(keep=False), generated)
    out["alert_uid"] = ids
    out["scenario"] = session_id
    out["attack_phase"] = None

    reasons = np.where(out["title"].isna() & out["raw_text"].isna(), "no title or raw log", None)
    out["is_valid"] = pd.isna(reasons)
    out["invalid_reasons"] = reasons
    for c in FLOAT_COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    for c in INT_COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int64")
    for c in BOOL_COLS:
        out[c] = out[c].astype("boolean")
    out["source_file"] = data["source_file"].to_numpy()
    out["source_ref"] = data["source_ref"].to_numpy()
    out["record_hash"] = [hashlib.md5(r.encode()).hexdigest() for r in record_json]

    valid = out[out["is_valid"]].reset_index(drop=True)
    invalid = out[~out["is_valid"]].reset_index(drop=True)
    missing = {f: int(valid[f].isna().sum()) for f in ("timestamp_epoch", "title", "srcip", "dstip", "host_ip",
                                                       "severity_level", "detector_source")}
    stats = {"extracted": int(n_in), "duplicates": int(dup.sum()), "normalized": int(len(valid)),
             "invalid": int(len(invalid)), "missing_values": missing}
    return valid, invalid, stats, warnings
