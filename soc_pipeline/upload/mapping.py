"""Column detection: which uploaded column holds which Part A field.

Each Part A field has a list of known column names (Wazuh exports flattened with dots,
common SIEM names, and the Part A names themselves). A name match is checked against
the content (timestamps must parse, IP columns must hold IPs); anything uncertain is
shown to the analyst to confirm or correct before normalisation.
"""

import re

import pandas as pd

from upload.ingest import IP_RE, PROVENANCE

# field -> (label shown to the analyst, normalised column names, content check)
FIELDS = {
    "alert_uid": ("Alert ID", ["alertuid", "id", "alertid", "eventid", "uid", "recordid"], None),
    "timestamp": ("Timestamp", ["timestamp", "timestampiso", "timestampepoch", "time", "datetime", "date", "eventtime",
                                "timegenerated", "eventtimestamp", "createdat", "detecttime", "starttime"], "time"),
    "title": ("Alert title", ["title", "ruledescription", "description", "alertname", "alerttitle", "alertsignature",
                              "signature", "alert", "rulename", "eventname", "name", "msg", "summary", "rule"], "text"),
    "srcip": ("Source IP", ["srcip", "sourceip", "datasrcip", "srcaddr", "src", "sourceaddress", "clientip", "sip",
                            "ipsrc", "attackerip", "sourceipaddress"], "ip"),
    "dstip": ("Destination IP", ["dstip", "destip", "datadstip", "datadestip", "destinationip", "dst",
                                 "destinationaddress", "dip", "serverip", "targetip", "ipdst"], "ip"),
    "host_ip": ("Host IP", ["hostip", "agentip", "deviceip", "sensorip", "reportingip", "host"], "ip"),
    "host_name": ("Host name", ["hostname", "agentname", "computer", "computername", "devicename", "sensor"], None),
    "severity_level": ("Wazuh rule level (0-15)", ["severitylevel", "rulelevel", "level", "severity", "priority"], "level"),
    "raw_text": ("Raw log", ["rawtext", "fulllog", "rawlog", "raw", "log", "rawmessage", "message", "event", "payload"], "text"),
    "rule_id": ("Rule ID", ["ruleid", "rulenumber"], None),
    "rule_signature_id": ("Suricata signature (gid:sid:rev)", ["rulesignatureid", "signatureid", "dataid",
                                                               "dataalertsignatureid", "sid"], None),
    "wazuh_groups": ("Rule groups / tags", ["wazuhgroups", "rulegroups", "groups", "tags"], None),
    "mitre_technique": ("ATT&CK technique name (from the alert)", ["mitretechnique", "rulemitretechnique", "technique",
                                                                   "techniquename", "attacktechnique"], None),
    "mitre_tactic": ("ATT&CK tactic (from the alert)", ["mitretactic", "rulemitretactic", "tactic", "tactics"], None),
    "mitre_id": ("ATT&CK technique ID (from the alert)", ["mitreid", "rulemitreid", "techniqueid", "attackid",
                                                          "mitreattackid"], None),
    "detector_source": ("Detector (wazuh / aminer)", ["detectorsource", "detector", "sourcetype", "product", "tool"], None),
    "component_category": ("Component category", ["componentcategory"], None),
    "location": ("Log location", ["location", "logfile", "path"], None),
    "is_dedup_summary": ("Wazuh de-duplication summary flag", ["isdedupsummary"], None),
    "is_training_mode": ("AMiner training-mode flag", ["istrainingmode"], None),
}
REQUIRED_ANY = ("title", "raw_text")          # at least one, or nothing can be templated
RECOMMENDED = ("timestamp", "srcip")          # needed for scoring / burst context


def norm(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _content_ok(series, check):
    s = series[series.astype(str).str.strip() != ""].astype(str).head(500)
    if len(s) == 0:
        return False
    if check == "ip":
        return s.str.contains(IP_RE).mean() >= 0.5
    if check == "time":
        numeric = pd.to_numeric(s, errors="coerce")
        if numeric.notna().mean() >= 0.9:
            return bool(numeric.between(1e8, 1e13).mean() >= 0.9)  # epoch seconds or milliseconds
        return pd.to_datetime(s, errors="coerce", utc=True, format="mixed").notna().mean() >= 0.8
    if check == "level":
        return pd.to_numeric(s, errors="coerce").notna().mean() >= 0.9
    if check == "text":
        return s.str.len().mean() >= 4
    return True


def detect(df):
    """{field: {"column", "confidence": high | medium, "reason"}} for fields found in df."""
    columns = [c for c in df.columns if c not in PROVENANCE]
    by_norm = {}
    for c in columns:
        by_norm.setdefault(norm(c), c)
    found, used = {}, set()
    for field, (_, names, check) in FIELDS.items():
        for rank, n in enumerate(names):
            col = by_norm.get(n)
            if col is None or col in used:
                continue
            ok = check is None or _content_ok(df[col], check)
            if not ok and check in ("time", "ip"):
                continue  # a "time" column that does not parse is not the timestamp
            confidence = "high" if ok and rank < 3 else "medium"
            found[field] = {"column": col, "confidence": confidence,
                            "reason": f"column name '{col}'" + ("" if ok else ", but the values look unusual")}
            used.add(col)
            break
    # content fallback for the fields scoring depends on most
    for field, check in (("timestamp", "time"), ("srcip", "ip")):
        if field in found:
            continue
        for c in columns:
            if c not in used and _content_ok(df[c], check):
                found[field] = {"column": c, "confidence": "medium", "reason": f"values in '{c}' look like this field"}
                used.add(c)
                break
    return found


def problems(mapping):
    """Messages about missing fields for a mapping {field: column}."""
    out = []
    if not any(mapping.get(f) for f in REQUIRED_ANY):
        out.append("Map an alert title or a raw log column: without either, alerts cannot be matched to templates.")
    if not mapping.get("timestamp"):
        out.append("No timestamp: alerts can be matched and mapped to ATT&CK, but the severity model needs a time for "
                   "every alert, so they will not be scored.")
    if not mapping.get("srcip"):
        out.append("No source IP: the source-based burst features will be missing, which weakens the severity scores.")
    return out
