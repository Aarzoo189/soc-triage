"""Part F v2 - additional per-alert features from the raw log and from alert sequences.

Four feature groups, all general (no environment names, addresses or times):

  dns   - for alerts that carry a DNS query name: name length, longest label, number of
          labels, Shannon entropy of the longest label, share of non-alphanumeric
          characters. Exfiltration hides data in long, random-looking labels.
  auth  - login outcome (failure / success) from the rule groups and log text; the user
          name; failures for the same user and from the same source in the last 10 minutes
          and the last hour; "success after failures" (a success with 3+ failures for that
          user in the hour before); first appearance of the user in the environment.
  web   - for web-server access-log lines: POST request, URL length, path depth, PHP
          target, status class, known scanner/tool user agent; and for sudo/audit lines:
          access to credential files, a working directory inside a web root.
  seq   - the previous alert type from the same source (or host) and the seconds since it.

Every count or "first seen" uses only alerts at or before the current one in the same
environment, in time order, like the v1 burst features.

Used by part_f_severity_v2.py (research run) and by inference on new alerts.
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import math
import re
from collections import Counter

import numpy as np
import pandas as pd

DNS_RE = re.compile(r"query\[\w+\]\s+(\S+)\s+from|DNS Query (?:to|for)\s+(\S+)|\bquery:\s*(\S+)", re.I)
HTTP_RE = re.compile(r'"(GET|POST|PUT|HEAD|DELETE|OPTIONS|PATCH|PROPFIND|CONNECT|TRACE)\s+(\S+)[^"]*"\s+(\d{3})(?:\s+\S+\s+"[^"]*"\s+"([^"]*)")?')
TOOL_UA_RE = re.compile(r"wpscan|nmap|sqlmap|nikto|dirb|gobuster|hydra|masscan|zgrab|curl/|wget/|python-requests|go-http-client|libwww", re.I)
USER_RE = re.compile(r"user=<([^>]+)>|\buser=([^\s,;]+)|Accepted \S+ for (\S+)|Failed password for (?:invalid user )?(\S+)|"
                     r"authentication failure;.*?\buser=(\S+)|\bfor user (\S+)|acct=\"([^\"]+)\"")
FAIL_RE = re.compile(r"authentication failure|Failed password|auth failed|Login failed|login failure|invalid user", re.I)
SUCCESS_RE = re.compile(r"\bLogin: user=|Accepted (?:password|publickey)|session opened|authentication success|res=success", re.I)
CRED_FILE_RE = re.compile(r"/etc/(?:shadow|passwd|sudoers|gshadow)|id_rsa|\.ssh/authorized_keys", re.I)
WEBROOT_RE = re.compile(r"PWD=/(?:var/www|srv/www|usr/share/nginx)|/wp-content/uploads", re.I)

DNS_COLS = ["dns_name_len", "dns_max_label_len", "dns_n_labels", "dns_label_entropy", "dns_nonalnum_share"]
WEB_COLS = ["http_post", "url_len", "url_depth", "url_php", "http_status_class", "ua_tool",
            "cred_file_access", "cwd_webroot"]
AUTH_COLS = ["auth_fail", "auth_success", "user_fail_10min", "user_fail_1h", "src_fail_10min",
             "success_after_fail", "user_is_first"]
SEQ_COLS = ["src_prev_template", "src_prev_gap"]
GROUPS = {"dns": DNS_COLS, "web": WEB_COLS, "auth": AUTH_COLS, "seq": SEQ_COLS}
V2_CATEGORICAL = ["src_prev_template"]


def entropy(s):
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def parse_row(raw, groups):
    """Raw-log features of one alert (no state); missing where the log has no such field."""
    raw = raw if isinstance(raw, str) else ""
    groups = groups if isinstance(groups, str) else ""
    out = {}
    m = DNS_RE.search(raw)
    if m:
        name = next(g for g in m.groups() if g).strip(".")
        labels = [x for x in name.split(".") if x]
        longest = max(labels, key=len) if labels else ""
        out.update(dns_name_len=len(name), dns_max_label_len=len(longest), dns_n_labels=len(labels),
                   dns_label_entropy=entropy(longest),
                   dns_nonalnum_share=sum(not c.isalnum() and c not in ".-" for c in name) / max(len(name), 1))
    h = HTTP_RE.search(raw)
    if h:
        method, url, status, ua = h.groups()
        path = url.split("?")[0]
        out.update(http_post=float(method == "POST"), url_len=len(url), url_depth=path.count("/"),
                   url_php=float(path.lower().endswith(".php")), http_status_class=int(status) // 100,
                   ua_tool=float(bool(TOOL_UA_RE.search(ua or ""))))
    if "COMMAND=" in raw or "type=" in raw or "sudo" in groups:
        out.update(cred_file_access=float(bool(CRED_FILE_RE.search(raw))), cwd_webroot=float(bool(WEBROOT_RE.search(raw))))
    fail = "authentication_failed" in groups or "authentication_failures" in groups or bool(FAIL_RE.search(raw))
    success = (not fail) and ("authentication_success" in groups or bool(SUCCESS_RE.search(raw)))
    u = USER_RE.search(raw)
    out.update(auth_fail=float(fail), auth_success=float(success),
               user=(next((g for g in u.groups() if g), None) if u and (fail or success) else None))
    return out


def raw_features(raw_text, wazuh_groups):
    rows = [parse_row(r, g) for r, g in zip(raw_text, wazuh_groups)]
    df = pd.DataFrame(rows, columns=DNS_COLS + WEB_COLS + ["auth_fail", "auth_success", "user"])
    return df


def _window_event_counts(key, t, event, seconds):
    """Rows sorted by (key, t): events with the same key in [t - seconds, t], this row included."""
    composite = key.astype(np.float64) * 1e9 + (t - t.min())
    lo = np.searchsorted(composite, composite - seconds, side="left")
    cum = np.cumsum(event)
    before = np.where(lo > 0, cum[np.maximum(lo - 1, 0)], 0)
    return cum - before


def stateful_features(scenario, t, entity, template, user, auth_fail, auth_success):
    """Auth-sequence and alert-sequence features; inputs are aligned arrays for one alert table."""
    n = len(t)
    out = pd.DataFrame(index=np.arange(n), columns=AUTH_COLS[2:] + SEQ_COLS, dtype=float)

    def keyed(cols):
        valid = pd.notna(cols[1])
        k = pd.DataFrame({"s": scenario, "k": cols[1]})[valid].groupby(["s", "k"], sort=False).ngroup().to_numpy()
        idx = np.flatnonzero(valid)
        order = np.lexsort((idx, t[idx], k))
        return idx[order], k[order], t[idx][order]

    fail = np.asarray(auth_fail, float)
    succ = np.asarray(auth_success, float)
    # failures of the same user
    idx, k, tt = keyed((scenario, user))
    if len(idx):
        out.loc[idx, "user_fail_10min"] = _window_event_counts(k, tt, fail[idx], 600)
        out.loc[idx, "user_fail_1h"] = _window_event_counts(k, tt, fail[idx], 3600)
        first = np.r_[True, k[1:] != k[:-1]]
        out.loc[idx, "user_is_first"] = first.astype(float)
        prior_fail_1h = _window_event_counts(k, tt, fail[idx], 3600) - fail[idx]
        out.loc[idx, "success_after_fail"] = ((succ[idx] == 1) & (prior_fail_1h >= 3)).astype(float)
    # failures from the same source
    idx, k, tt = keyed((scenario, entity))
    if len(idx):
        out.loc[idx, "src_fail_10min"] = _window_event_counts(k, tt, fail[idx], 600)
        same = np.r_[False, k[1:] == k[:-1]]
        prev_tpl = np.r_[-1, np.asarray(template)[idx][:-1]]
        prev_gap = np.r_[np.nan, np.diff(tt)]
        out.loc[idx, "src_prev_template"] = np.where(same, prev_tpl, np.nan)
        out.loc[idx, "src_prev_gap"] = np.where(same, prev_gap, np.nan)
    return out.astype(float)


def v2_features(alerts, template_ids):
    """All v2 features for an alert table with scenario, timestamp_epoch, srcip, host_ip,
    raw_text and wazuh_groups columns, aligned with template_ids."""
    raw = raw_features(alerts["raw_text"].to_numpy(), alerts["wazuh_groups"].to_numpy())
    entity = alerts["srcip"].fillna("host:" + alerts["host_ip"].fillna("?")).to_numpy()
    state = stateful_features(alerts["scenario"].to_numpy(), alerts["timestamp_epoch"].to_numpy(dtype=float), entity,
                              np.asarray(template_ids), raw["user"].to_numpy(), raw["auth_fail"].to_numpy(),
                              raw["auth_success"].to_numpy())
    feats = pd.concat([raw.drop(columns="user").reset_index(drop=True), state], axis=1)
    feats["src_prev_template"] = feats["src_prev_template"].where(feats["src_prev_template"] >= 0)
    return feats.astype(np.float32)
