"""Upload & Analyze page of the SOC triage dashboard (analyst mode).

Upload CSV or PDF alert files -> review the extracted records and confirm the field mapping
-> normalise onto the Part A schema -> analyse with the trained models -> investigate the
session (overview, alert queue, groups, ATT&CK, assistant, exports).

Uploads never touch the research data: each one is an isolated session under
soc_outputs/uploads/, which can be reopened or deleted from the sidebar.
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import json
import os
import time
from datetime import datetime, timezone

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from alert_names import display_titles, rule_names
from upload import ask, cards, enrich, ingest, mapping, normalize, report, sessions
from upload.config import MAX_CARDS, MAX_FILE_MB, MAX_FILES, MAX_RECORDS

TIERS = ["critical", "high", "medium", "low", "not scored"]
TIER_COLOURS = {"low": "#8B949E", "medium": "#4E8FD1", "high": "#E0A030", "critical": "#E5534B", "not scored": "#484F58"}
TIER_BADGE = {"low": "gray", "medium": "blue", "high": "orange", "critical": "red", "not scored": "gray"}
SOURCE_BADGE = {"reference": ":blue-badge[Part C reference cluster]",
                "approximate": ":orange-badge[new alert types placed in a reference cluster by similarity]",
                "upload": ":violet-badge[upload-only group: number unrelated to Part C]",
                "unassigned": ":gray-badge[unknown alert types, not assigned]"}
QUEUE_ROWS = 500
BURST_LABELS = {
    "src_count_60s": "From this source, last minute", "src_count_1h": "From this source, last hour",
    "src_distinct_templates": "Alert types from this source so far", "src_seconds_since_first": "Seconds since source first seen",
    "tpl_count_10min": "This alert type, last 10 min", "host_count_10min": "On this host, last 10 min",
}

st.markdown("""
<style>
  .block-container {padding-top: 2.2rem; padding-bottom: 2rem;}
  [data-testid="stMetricValue"] {font-size: 1.6rem;}
  [data-testid="stMetricLabel"] p {font-size: 0.78rem; letter-spacing: .04em; text-transform: uppercase; opacity: .75;}
  .muted {opacity:.7; font-size:.85rem;}
  pre code {white-space: pre-wrap !important;}
  .kv {display:grid; grid-template-columns: 1fr auto; gap:.25rem 1rem; font-size:.9rem;}
  .kv .k {opacity:.7;} .kv .v {font-weight:600; text-align:right; overflow-wrap:anywhere;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers

def badge(tier):
    return f":{TIER_BADGE.get(tier, 'gray')}-badge[{str(tier).upper()}]"


def show(v):
    return "–" if v is None or (not isinstance(v, str) and pd.isna(v)) or v in ("", "nan") else v


def kv(rows):
    st.markdown("<div class='kv'>" + "".join(f"<div class='k'>{k}</div><div class='v'>{show(v)}</div>" for k, v in rows)
                + "</div>", unsafe_allow_html=True)


def hbar(series, colour, value_format=",", height=None):
    data = series.rename("value").rename_axis("label").reset_index()
    if data.empty:
        st.caption("Nothing to show.")
        return
    base = alt.Chart(data, height=height or max(60, 26 * len(data))).encode(
        y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
        x=alt.X("value:Q", title=None, axis=None, scale=alt.Scale(domainMin=0)))
    chart = base.mark_bar(color=colour, cornerRadiusEnd=2) + base.mark_text(align="left", dx=4, color="#C9D1D9").encode(
        text=alt.Text("value:Q", format=value_format))
    st.altair_chart(chart.configure_view(stroke=None), width="stretch")


def tier_bars(tiers, height=None):
    """Alerts per tier in a fixed order, coloured by tier, every bar labelled (small counts stay visible)."""
    data = tiers.reindex(TIERS, fill_value=0).rename("alerts").rename_axis("tier").reset_index()
    data = data[data["alerts"] > 0]
    base = alt.Chart(data, height=height or 30 * len(data) + 10).encode(
        y=alt.Y("tier:N", sort=TIERS, title=None, axis=alt.Axis(labelOverlap=False)),
        x=alt.X("alerts:Q", title=None, axis=None, scale=alt.Scale(type="symlog")))
    bars = base.mark_bar(cornerRadiusEnd=2).encode(
        color=alt.Color("tier:N", scale=alt.Scale(domain=TIERS, range=[TIER_COLOURS[t] for t in TIERS]), legend=None),
        tooltip=["tier:N", alt.Tooltip("alerts:Q", format=",")])
    text = base.mark_text(align="left", dx=4, color="#C9D1D9").encode(text=alt.Text("alerts:Q", format=","))
    st.altair_chart((bars + text).configure_view(stroke=None), width="stretch")
    st.caption("Bar length on a log scale so that small tiers stay visible.")


def tier_style(styler, column="tier"):
    return styler.map(lambda v: f"color: {TIER_COLOURS.get(v, 'inherit')}; font-weight: 600", subset=[column])


@st.cache_resource(show_spinner="Loading the trained models (first use only) ...")
def models():
    return enrich.resources()


@st.cache_data(show_spinner=False, max_entries=4)
def load_session(sid, stamp):
    alerts = sessions.read_parquet(sid, "normalized.parquet")
    res = sessions.read_parquet(sid, "results.parquet")
    a = alerts.set_index("alert_uid").loc[res["alert_uid"]].reset_index()
    view = pd.concat([res, a[["timestamp_epoch", "timestamp_iso", "title", "srcip", "dstip", "host_ip", "host_name",
                              "detector_source", "source_file", "source_ref"]]], axis=1)
    view["time"] = pd.to_datetime(view["timestamp_epoch"], unit="s", utc=True)
    # generic Wazuh IDS titles get their Suricata rule name (display only)
    view["display_title"] = display_titles(view["title"], view["signature"], rule_names(models()["known"]),
                                           a["raw_text"]).to_numpy()
    return alerts, res, view


def session_stamp(sid):
    p = sessions.path(sid, "results.parquet")
    return os.path.getmtime(p) if os.path.exists(p) else 0


# ---------------------------------------------------------------- sidebar: sessions

all_sessions = sessions.list_sessions()
with st.sidebar:
    st.markdown("### :material/upload_file: Upload & Analyze")
    st.caption("Analyst mode · uploaded files only · research data untouched")
    ids = [None] + [s["id"] for s in all_sessions]
    names = {s["id"]: f"{s['name']} · {s['id'][:8]} {s['id'][9:13]} · {s['status']}" for s in all_sessions}
    current = st.session_state.get("upload_sid")
    chosen = st.selectbox("Upload session", ids, index=ids.index(current) if current in ids else 0,
                          format_func=lambda i: "+ New upload" if i is None else names[i])
    if chosen != current:
        st.session_state["upload_sid"] = chosen
        st.rerun()
    if chosen:
        with st.expander("Delete this session"):
            st.caption("Removes the uploaded files and every result derived from them.")
            if st.checkbox("I understand this cannot be undone", key=f"del_ok_{chosen}"):
                if st.button("Delete session", type="primary"):
                    sessions.delete(chosen)
                    st.session_state["upload_sid"] = None
                    st.rerun()
    st.divider()
    st.caption(f"Limits: {MAX_FILE_MB} MB per file, {MAX_FILES} files, {MAX_RECORDS:,} alerts per session. "
               "Everything runs on this computer; the LLM is the local Ollama model.")


# ---------------------------------------------------------------- step 1: upload

def step_upload():
    st.markdown("## Upload & Analyze")
    st.caption("Analyse your own alert files with the trained research models. Files are parsed, never executed.")
    files = st.file_uploader("Alert files (CSV or PDF)", type=["csv", "tsv", "txt", "pdf"], accept_multiple_files=True,
                             help="CSV exports from Wazuh/Suricata/AMiner work best. PDFs must be text-based "
                                  "and list alerts in a table or as timestamped lines.")
    if not files:
        with st.container(border=True):
            st.markdown("**What happens to an upload**")
            st.markdown("1. Records are extracted and you confirm which column holds which field.\n"
                        "2. Alerts are normalised onto the Part A schema.\n"
                        "3. Known alert types reuse their Part C cluster and Part D ATT&CK mapping; new types are "
                        "embedded with the Part B model and placed in a cluster only if they are close enough.\n"
                        "4. The Part F model predicts attack probability, phase and tier.\n"
                        "5. You can ask for LLM investigation summaries and question the data.")
        return
    rows, ok = [], []
    for f in files[:MAX_FILES]:
        data = f.getvalue()
        kind, err = ingest.validate(f.name, data)
        rows.append({"file": f.name, "size": f"{len(data) / 1024:,.1f} KB", "type": kind or "–",
                     "check": "ok" if not err else f"rejected: {err}"})
        if not err:
            ok.append((f.name, kind, data))
    if len(files) > MAX_FILES:
        st.warning(f"Only the first {MAX_FILES} files are used.")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if st.button("Extract records", type="primary", disabled=not ok):
        name = ok[0][0] if len(ok) == 1 else f"{ok[0][0]} + {len(ok) - 1} more"
        sid = sessions.create(name)
        bar = st.progress(0.0, "Extracting ...")
        meta_files, total = [], 0
        for i, (fname, kind, data) in enumerate(ok):
            bar.progress(i / len(ok), f"Extracting {fname} ...")
            sessions.save_file(sid, fname, data)
            entry = {"name": fname, "kind": kind, "size": len(data)}
            try:
                raw, info = (ingest.extract_csv if kind == "csv" else ingest.extract_pdf)(fname, data)
            except Exception as e:  # malformed or hostile file: report it, keep the others
                raw, info = None, {"message": f"Could not be read: {type(e).__name__}: {e}"}
            if raw is not None and total + len(raw) > MAX_RECORDS:
                raw = raw.head(max(0, MAX_RECORDS - total))
                info["message"] = (info.get("message", "") + f" Cut to stay within {MAX_RECORDS:,} records.").strip()
            if raw is not None and len(raw):
                sessions.write_parquet(sid, f"extracted_{i}.parquet", raw)
                total += len(raw)
            entry.update(records=0 if raw is None else len(raw), note=info.get("message", ""),
                         info={k: v for k, v in info.items() if k != "message"},
                         mapping={f: v["column"] for f, v in mapping.detect(raw).items()} if raw is not None else {},
                         detected={} if raw is None else mapping.detect(raw), index=i)
            meta_files.append(entry)
        sessions.update_meta(sid, files=meta_files, status="extracted")
        st.session_state["upload_sid"] = sid
        st.rerun()


# ---------------------------------------------------------------- step 2: review and map

def step_mapping(sid, meta):
    st.markdown(f"## Review the extracted records · {meta['name']}")
    st.caption("Confirm or correct which column holds each field. Fields marked medium or missing need a look.")
    usable = [f for f in meta["files"] if f["records"]]
    for f in meta["files"]:
        if not f["records"]:
            st.warning(f"**{f['name']}**: {f['note'] or 'no records'}")
            if f.get("info", {}).get("excerpt"):
                with st.expander("Text found in the file"):
                    st.code(f["info"]["excerpt"], language=None)
    if not usable:
        st.error("No alert records could be extracted from these files. Delete the session and upload a CSV export.")
        return
    new_mappings = {}
    for f in usable:
        raw = sessions.read_parquet(sid, f"extracted_{f['index']}.parquet")
        with st.container(border=True):
            st.markdown(f"**{f['name']}** · {f['records']:,} records · {f['kind'].upper()}")
            if f["note"]:
                st.caption(f["note"])
            info = f.get("info", {})
            if info.get("kind") == "csv":
                st.caption(f"Encoding {info.get('encoding')} · delimiter '{info.get('delimiter')}' · "
                           f"{info.get('malformed_lines_skipped', 0)} malformed lines skipped")
            st.dataframe(raw.head(20), hide_index=True, width="stretch", height=220)
            columns = ["(not in file)"] + [c for c in raw.columns if c not in ingest.PROVENANCE]
            detected = f.get("detected", {})
            chosen = {}
            fields = list(mapping.FIELDS)
            grid = st.columns(3)
            for j, field in enumerate(fields):
                label = mapping.FIELDS[field][0]
                d = detected.get(field)
                flag = "" if not d else (" ✓" if d["confidence"] == "high" else " (check)")
                current = f["mapping"].get(field)
                choice = grid[j % 3].selectbox(f"{label}{flag}", columns,
                                               index=columns.index(current) if current in columns else 0,
                                               key=f"map_{sid}_{f['index']}_{field}",
                                               help=d["reason"] if d else "not detected")
                chosen[field] = None if choice == "(not in file)" else choice
            for p in mapping.problems(chosen):
                st.warning(p)
            new_mappings[f["index"]] = chosen
    if st.button("Normalize", type="primary",
                 disabled=not all(any(m.get(x) for x in mapping.REQUIRED_ANY) for m in new_mappings.values())):
        with st.spinner("Normalising onto the Part A schema ..."):
            run_normalize(sid, meta, new_mappings)
        st.rerun()


def run_normalize(sid, meta, new_mappings):
    cats = models()["aminer_categories"]
    parts, invalid_parts, warnings = [], [], []
    stats = {"extracted": 0, "duplicates": 0, "normalized": 0, "invalid": 0}
    for f in meta["files"]:
        if f["index"] not in new_mappings:
            continue
        f["mapping"] = new_mappings[f["index"]]
        raw = sessions.read_parquet(sid, f"extracted_{f['index']}.parquet")
        valid, invalid, s, w = normalize.normalize(raw, f["mapping"], sid, cats, id_prefix=f"F{f['index'] + 1}-")
        parts.append(valid)
        invalid_parts.append(invalid)
        warnings += [f"{f['name']}: {x}" for x in w]
        for k in stats:
            stats[k] += s[k]
    alerts = pd.concat(parts, ignore_index=True)
    cross = alerts["record_hash"].duplicated()
    if cross.any():
        warnings.append(f"{int(cross.sum()):,} records appeared in more than one file; kept once.")
        stats["duplicates"] += int(cross.sum())
        stats["normalized"] -= int(cross.sum())
        alerts = alerts[~cross].reset_index(drop=True)
    clash = alerts["alert_uid"].duplicated(keep=False)
    if clash.any():  # the same alert ID in two files: prefix with the file number
        alerts.loc[clash, "alert_uid"] = alerts.loc[clash, "source_file"].map(
            {f["name"]: f"F{f['index'] + 1}-" for f in meta["files"]}) + alerts.loc[clash, "alert_uid"]
    stats["missing_values"] = {c: int(alerts[c].isna().sum()) for c in
                               ("timestamp_epoch", "title", "srcip", "dstip", "host_ip", "severity_level", "detector_source")}
    sessions.write_parquet(sid, "normalized.parquet", alerts)
    sessions.write_parquet(sid, "invalid.parquet", pd.concat(invalid_parts, ignore_index=True))
    sessions.update_meta(sid, files=meta["files"], stats=stats, warnings=warnings, status="normalized")


# ---------------------------------------------------------------- step 3: review normalised data

def step_review(sid, meta):
    st.markdown(f"## Normalised alerts · {meta['name']}")
    s = meta["stats"]
    cols = st.columns(4)
    for col, (label, v) in zip(cols, [("Records extracted", s["extracted"]), ("Normalised", s["normalized"]),
                                      ("Invalid", s["invalid"]), ("Duplicates removed", s["duplicates"])]):
        with col.container(border=True):
            st.metric(label, f"{v:,}")
    left, right = st.columns([2, 3])
    with left, st.container(border=True):
        st.markdown("**Missing values among normalised alerts**")
        hbar(pd.Series(s["missing_values"]).rename({"timestamp_epoch": "timestamp"}), TIER_COLOURS["high"])
    with right, st.container(border=True):
        st.markdown("**Validation warnings**")
        for w in meta.get("warnings", []) or ["None."]:
            st.markdown(f"- {w}")
    alerts = sessions.read_parquet(sid, "normalized.parquet")
    with st.container(border=True):
        st.markdown("**Preview (Part A schema)**")
        st.dataframe(alerts[["alert_uid", "timestamp_iso", "title", "srcip", "dstip", "host_ip", "severity_level",
                             "detector_source", "component_category", "rule_signature_id", "wazuh_groups", "mitre_id",
                             "source_file", "source_ref"]].head(200), hide_index=True, width="stretch", height=300)
    invalid = sessions.read_parquet(sid, "invalid.parquet")
    if invalid is not None and len(invalid):
        with st.expander(f"{len(invalid):,} invalid records"):
            st.dataframe(invalid[["source_file", "source_ref", "invalid_reasons", "extra_json"]], hide_index=True)
    c1, c2, _ = st.columns([1, 2, 3])
    if c1.button("Back to mapping"):
        sessions.update_meta(sid, status="extracted")
        st.rerun()
    if c2.button("Analyze with the trained models", type="primary", disabled=s["normalized"] == 0):
        models()
        bar = st.progress(0.0, "Starting ...")
        t = time.time()
        try:
            enrich.analyze(sid, lambda step, frac: bar.progress(min(frac, 1.0), step))
        except MemoryError:
            st.error("Not enough memory for this upload. Split the file into smaller parts.")
            return
        sessions.update_meta(sid, status="analyzed", analyzed=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             analysis_seconds=round(time.time() - t, 1))
        st.rerun()


# ---------------------------------------------------------------- investigation dashboard

def investigation(sid, meta):
    alerts, res, view = load_session(sid, session_stamp(sid))
    saved_cards = sessions.load_json(sid, "cards.json", {})
    st.markdown(f"## {meta['name']}")
    st.caption(f"Upload session {sid} · {len(view):,} alerts · analysed {meta.get('analyzed', '')[:16].replace('T', ' ')} UTC "
               f"in {meta.get('analysis_seconds', '–')} s · tiers and phases are model predictions, not confirmed incidents")
    tabs = st.tabs([":material/dashboard: Overview", ":material/list_alt: Alert queue", ":material/hub: Clusters",
                    ":material/shield: ATT&CK", ":material/forum: Assistant", ":material/download: Export"])
    with tabs[0]:
        tab_overview(meta, view, saved_cards)
    with tabs[1]:
        tab_queue(sid, view, alerts, saved_cards)
    with tabs[2]:
        tab_clusters(sid, view, alerts, res, saved_cards)
    with tabs[3]:
        tab_attack(sid, view)
    with tabs[4]:
        tab_assistant(sid, view, alerts, res)
    with tabs[5]:
        tab_export(sid, meta, alerts, res, saved_cards)


def tab_overview(meta, view, saved_cards):
    s = meta["stats"]
    tiers = view["tier"].value_counts()
    row1 = [("Uploaded", s["extracted"]), ("Processed", len(view)), ("Invalid", s["invalid"]),
            ("Duplicates", s["duplicates"]), ("Critical", int(tiers.get("critical", 0))), ("High", int(tiers.get("high", 0)))]
    row2 = [("Known types", view.loc[view["known_template"], "semantic_text"].nunique()),
            ("Unknown types", view.loc[~view["known_template"], "semantic_text"].nunique()),
            ("Groups", view["group"].nunique()), ("Not scored", int(tiers.get("not scored", 0))),
            ("Low reliability", int((view["reliability"] == "reduced").sum())),
            ("Source IPs", view["srcip"].nunique())]
    helps = {"Known types": "alert types (templates) seen in the research data",
             "Unknown types": "alert types the models never saw; scored without template, cluster or ATT&CK information",
             "Groups": "Part C clusters, approximate placements, upload-only groups and the unassigned group",
             "Not scored": "alerts without a usable timestamp: the severity model needs one",
             "Low reliability": "unknown alert type or a detector other than Wazuh/AMiner"}
    for row in (row1, row2):
        cols = st.columns(6)
        for col, (label, v) in zip(cols, row):
            with col.container(border=True):
                st.metric(label, f"{v:,}", help=helps.get(label))

    left, mid, right = st.columns([2, 3, 2])
    with left, st.container(border=True):
        st.markdown("**Severity distribution**")
        tier_bars(tiers)
    with mid, st.container(border=True):
        st.markdown("**Alerts over time**")
        timed = view.dropna(subset=["time"])
        if len(timed):
            span = (timed["time"].max() - timed["time"].min()).total_seconds()
            freq, fmt = ("1min", "%H:%M") if span <= 6 * 3600 else ("1h", "%d %b %H:%M") if span <= 7 * 86400 else ("1D", "%d %b")
            per = timed.assign(bin=timed["time"].dt.floor(freq).dt.tz_localize(None)).groupby(["bin", "tier"]).size() \
                .rename("alerts").reset_index()
            st.altair_chart(alt.Chart(per, height=200).mark_bar().encode(
                x=alt.X("bin:T", title=None, axis=alt.Axis(format=fmt, labelAngle=0)), y=alt.Y("sum(alerts):Q", title="alerts"),
                color=alt.Color("tier:N", scale=alt.Scale(domain=TIERS, range=[TIER_COLOURS[t] for t in TIERS]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=[alt.Tooltip("bin:T", format="%d %b %H:%M"), "tier:N", "alerts:Q"]), width="stretch")
        else:
            st.caption("No timestamps in this upload.")
    with right, st.container(border=True):
        st.markdown("**Predicted attack phase (medium and above)**")
        sel = view[view["tier"].isin(["critical", "high", "medium"])]
        phases = sel["predicted_phase"].replace({"": np.nan, "benign": np.nan}).dropna().value_counts().head(8)
        hbar(phases, TIER_COLOURS["high"])
        if not len(phases):
            st.caption("No medium-or-higher alert has an attack phase as its most likely class.")

    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        st.markdown("**Groups requiring investigation**")
        ranked = cards.rank_groups(view)
        table = pd.DataFrame({"group": [enrich.group_label(k, saved_cards) for k in ranked.index],
                              "alerts": ranked["alerts"], "critical": ranked["critical"], "high": ranked["high"],
                              "max attack prob.": ranked["max_p_attack"], "unknown types": ranked["unknown_templates"]})
        st.dataframe(table, hide_index=True, width="stretch", height=300,
                     column_config={"max attack prob.": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
    with right, st.container(border=True):
        st.markdown("**Top source IPs (high and critical)**")
        hi = view[view["tier"].isin(["critical", "high"])]
        src = hi["srcip"].dropna().value_counts().head(8)
        if len(src):
            hbar(src, TIER_COLOURS["critical"], height=260)
        else:
            st.caption("No high or critical alert with a source IP. Top sources overall:")
            hbar(view["srcip"].dropna().value_counts().head(8), TIER_COLOURS["medium"], height=220)


def tab_queue(sid, view, alerts, saved_cards):
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([2, 2, 3, 2])
        tiers = c1.multiselect("Tier", TIERS, default=[t for t in ("critical", "high") if (view["tier"] == t).any()],
                               key=f"q_tier_{sid}")
        phases = c2.multiselect("Predicted phase", sorted(p for p in view["predicted_phase"].unique() if p),
                                placeholder="Any phase", key=f"q_phase_{sid}")
        groups = c3.multiselect("Cluster / group", sorted(view["group"].unique()),
                                format_func=lambda k: enrich.group_label(k, saved_cards), placeholder="Any group",
                                key=f"q_group_{sid}")
        text = c4.text_input("Search", placeholder="IP, title, alert ID ...", key=f"q_text_{sid}")
    q = view[view["tier"].isin(tiers)] if tiers else view
    if phases:
        q = q[q["predicted_phase"].isin(phases)]
    if groups:
        q = q[q["group"].isin(groups)]
    if text:
        hay = (q["alert_uid"].astype(str) + " " + q["display_title"].fillna("") + " " + q["srcip"].fillna("") + " "
               + q["dstip"].fillna(""))
        q = q[hay.str.contains(text, case=False, regex=False)]
    order = pd.Categorical(q["tier"], categories=TIERS[::-1], ordered=True)
    q = q.assign(_o=order).sort_values(["_o", "attack_log_odds"], ascending=[False, False], na_position="last")
    shown = q.head(QUEUE_ROWS)
    st.caption(f"{len(q):,} matching alerts · showing the top {len(shown)} · select a row for details")
    table = pd.DataFrame({
        "alert ID": shown["alert_uid"], "time (UTC)": shown["time"].dt.strftime("%Y-%m-%d %H:%M:%S").fillna("–"),
        "title": shown["display_title"].fillna(""), "source IP": shown["srcip"].fillna("–"), "destination IP": shown["dstip"].fillna("–"),
        "predicted phase": shown["predicted_phase"].replace("", "–"), "attack prob.": shown["p_attack"],
        "tier": shown["tier"], "cluster": shown["group"].map(lambda k: enrich.group_label(k)),
        "ATT&CK": shown["technique_ids"].replace("", "–").str.replace("|", ", "),
    })
    event = st.dataframe(tier_style(table.style), hide_index=True, width="stretch", height=380, on_select="rerun",
                         selection_mode="single-row", key=f"queue_{sid}",
                         column_config={"attack prob.": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
                                        "title": st.column_config.TextColumn(width="large")})
    rows = event.selection.rows if event and event.selection else []
    if rows:
        alert_detail(sid, shown.iloc[rows[0]], alerts, saved_cards)


def alert_detail(sid, r, alerts, saved_cards):
    a = alerts.loc[alerts["alert_uid"] == r["alert_uid"]].iloc[0]
    with st.container(border=True):
        st.markdown(f"{badge(r['tier'])} &nbsp; **{show(r['display_title'])}**")
        st.caption(f"{r['alert_uid']} · {show(a['timestamp_iso'])} · {a['source_file']} ({a['source_ref']}) · "
                   f"{enrich.group_label(r['group'], saved_cards)}")
        if r["reliability"] != "normal":
            st.warning(f"Reliability: **{r['reliability']}** — {r['reliability_notes']}")
        m = st.columns(4)
        m[0].metric("Attack probability", "–" if pd.isna(r["p_attack"]) else f"{r['p_attack']:.3f}")
        m[1].metric("Predicted phase", show(r["predicted_phase"]).replace("_", " "))
        m[2].metric("Severity score", "–" if pd.isna(r["severity"]) else f"{r['severity']:.2f}")
        m[3].metric("Wazuh rule level", "–" if pd.isna(a["severity_level"]) else int(a["severity_level"]))
        left, right = st.columns([3, 2])
        with left:
            st.markdown(f"**ATT&CK** {r['technique_ids'].replace('|', ', ') or 'none'} "
                        f"<span class='muted'>({r['basis']})</span>", unsafe_allow_html=True)
            st.caption(r["justification"])
            st.markdown("**Raw log**")
            st.code(show(a["raw_text"]), language=None)
            t1, t2 = st.tabs(["Extracted fields (as uploaded)", "Normalised fields (Part A schema)"])
            with t1:
                try:
                    st.json(json.loads(a["extra_json"]), expanded=True)
                except (TypeError, ValueError):
                    st.code(show(a["extra_json"]), language=None)
            with t2:
                fields = {k: v for k, v in a.items() if k not in ("raw_text", "extra_json") and not
                          (v is None or (not isinstance(v, str) and pd.isna(v)))}
                st.dataframe(pd.DataFrame({"field": list(fields), "value": [str(v) for v in fields.values()]}),
                             hide_index=True, width="stretch")
        with right:
            st.markdown("**Phase probabilities**")
            probs = pd.Series({c[2:].replace("_", " "): float(r[c]) for c in r.index
                               if c.startswith("p_") and c not in ("p_attack", "p_attack_calibrated") and pd.notna(r[c])})
            hbar(probs.sort_values(ascending=False).head(5), TIER_COLOURS["medium"], value_format=".3f")
            st.markdown("**Evidence behind the prediction**")
            rows = [("Alert type", "known" + (" (title match)" if r["match_type"] == "title" else "") if r["known_template"]
                     else "unknown (not seen in training)"),
                    ("Cluster assignment", r["cluster_source"])]
            if not r["known_template"]:
                unk = sessions.read_parquet(sid, "unknown_templates.parquet").set_index("template_uid")
                if r["template_id"] in unk.index:
                    u = unk.loc[r["template_id"]]
                    rows += [("Closest known type", u["nearest_known_title"]),
                             ("Similarity to it", f"{u['nearest_known_similarity']:.2f}")]
            rows += [(label, "–" if pd.isna(r.get(c)) else f"{int(r[c]):,}") for c, label in BURST_LABELS.items()]
            kv(rows)


def tab_clusters(sid, view, alerts, res, saved_cards):
    ranked = cards.rank_groups(view)
    top_bar = st.columns([3, 2, 2])
    key = top_bar[0].selectbox("Cluster / group", ranked.index.tolist(),
                               format_func=lambda k: enrich.group_label(k, saved_cards), key=f"cl_{sid}")
    up = cards.ollama_up()
    with top_bar[1]:
        st.write("")
        if st.button(f"Summarise the top {MAX_CARDS} groups", disabled=not up, help=None if up else "Start Ollama first",
                     key=f"sumtop_{sid}"):
            run_cards(sid, res, alerts, cards.default_groups(res))
    with top_bar[2]:
        st.write("")
        n_unassigned = view.loc[view["group"] == "unassigned", "semantic_text"].nunique()
        if st.button("Group the unknown alert types", disabled=n_unassigned < 3, key=f"ucl_{sid}",
                     help="Runs HDBSCAN on this upload's unassigned unknown alert types only. The groups get U-numbers; "
                          "Part C and its clusters are not changed."):
            n_tpl, n_groups = enrich.cluster_unknowns(sid)
            st.toast(f"{n_tpl} unknown alert types formed {n_groups} upload groups")
            st.rerun()

    sub = view[view["group"] == key]
    st.markdown(SOURCE_BADGE[sub["cluster_source"].iloc[0]])
    cols = st.columns(4)
    for col, (label, v) in zip(cols, [("Alerts", f"{len(sub):,}"), ("Alert types", sub["semantic_text"].nunique()),
                                      ("High + critical", int(sub["tier"].isin(["high", "critical"]).sum())),
                                      ("Mean attack probability", f"{sub['p_attack'].mean():.2f}" if sub["p_attack"].notna().any() else "–")]):
        with col.container(border=True):
            st.metric(label, v)
    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        c = saved_cards.get(key)
        if c:
            card = c["card"]
            st.markdown(f"#### {card.get('title', '')}")
            st.markdown({"passed": ":green-badge[grounding check passed]", "repaired": ":orange-badge[grounding check: repaired]",
                         "failed": ":red-badge[grounding check failed: verify]"}[c["grounding_status"]])
            st.write(card.get("summary", ""))
            st.markdown("**ATT&CK interpretation**")
            st.write(card.get("attack_interpretation", ""))
            st.markdown("**Recommended investigation steps**")
            st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(card.get("triage_steps", []), 1)))
            st.markdown("**Possible benign explanations**")
            st.write(card.get("benign_explanations", ""))
            st.caption("Supporting alerts: " + ", ".join(c["evidence"]["alert_ids"]))
            with st.expander("Facts the summary was written from"):
                st.code(c["context"], language=None)
        else:
            st.caption("No investigation summary for this group yet.")
            if st.button("Write a summary for this group", disabled=not up, key=f"sum_{sid}_{key}",
                         help=None if up else "Start Ollama first"):
                run_cards(sid, res, alerts, [key])
    with right:
        with st.container(border=True):
            st.markdown("**Severity tiers**")
            tier_bars(sub["tier"].value_counts())
        with st.container(border=True):
            st.markdown("**Predicted attack phases**")
            hbar(sub["predicted_phase"].replace("", np.nan).dropna().value_counts().head(5), TIER_COLOURS["high"])
        with st.container(border=True):
            st.markdown("**ATT&CK techniques**")
            t = sub["technique_ids"].replace("", np.nan).dropna().str.split("|").explode().value_counts()
            st.markdown(" ".join(f":blue-badge[{k} · {v:,}]" for k, v in t.items()) or "None mapped.")
    with st.container(border=True):
        st.markdown("**Alert types in this group**")
        types = sub.groupby("semantic_text").agg(alerts=("alert_uid", "size"), known=("known_template", "first"),
                                                 match=("match_type", "first"), basis=("basis", "first"),
                                                 ATTACK=("technique_ids", "first")).sort_values("alerts", ascending=False)
        st.dataframe(types.reset_index().rename(columns={"semantic_text": "alert type", "ATTACK": "ATT&CK"}),
                     hide_index=True, width="stretch")
    with st.container(border=True):
        st.markdown("**Supporting alert examples (highest risk)**")
        ex = sub.sort_values("attack_log_odds", ascending=False, na_position="last").head(10)
        st.dataframe(tier_style(pd.DataFrame({"alert ID": ex["alert_uid"], "time": ex["time"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                                              "tier": ex["tier"], "attack prob.": ex["p_attack"].round(3),
                                              "source IP": ex["srcip"], "title": ex["display_title"]}).style),
                     hide_index=True, width="stretch")


def run_cards(sid, res, alerts, keys):
    bar = st.progress(0.0, "Writing summaries ...")
    try:
        cards.generate(sid, res, alerts, keys,
                       lambda i, n, k: bar.progress(i / n, f"Summary {i + 1} of {n}: {enrich.group_label(k)} (about a minute each)"))
    except OSError as e:
        st.error(f"Ollama call failed: {e}")
        return
    st.rerun()


def tab_attack(sid, view):
    st.info("An ATT&CK mapping says which adversary behaviour an alert type can indicate. It is not proof that an "
            "attack happened or succeeded.", icon=":material/info:")
    mapped = view[view["technique_ids"] != ""]
    rows = []
    for (tids, names, tactics, basis), s in mapped.groupby(["technique_ids", "technique_names", "tactics", "basis"]):
        for tid, name in zip(tids.split("|"), (names.split("|") if names else [""] * len(tids.split("|")))):
            rows.append({"technique": tid, "name": name, "tactics": tactics.replace("|", ", "), "basis": basis,
                         "alerts": len(s), "high + critical": int(s["tier"].isin(["high", "critical"]).sum()),
                         "groups": ", ".join(sorted(s["group"].unique()))})
    tech = pd.DataFrame(rows)
    if len(tech):
        tech = tech.groupby(["technique", "name", "basis"], as_index=False).agg(
            tactics=("tactics", "first"), alerts=("alerts", "sum"), high_critical=("high + critical", "sum"),
            groups=("groups", lambda g: ", ".join(sorted(set(", ".join(g).split(", ")))))).sort_values("alerts", ascending=False)
    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        st.markdown("**Mapped techniques**")
        if len(tech):
            st.dataframe(tech.rename(columns={"high_critical": "high + critical"}), hide_index=True, width="stretch")
        else:
            st.caption("No alert in this upload has an ATT&CK mapping.")
    with right:
        with st.container(border=True):
            st.markdown("**Alerts per tactic**")
            tac = mapped["tactics"].str.split("|").explode().replace("", np.nan).dropna().value_counts()
            hbar(tac, TIER_COLOURS["medium"])
        with st.container(border=True):
            st.markdown("**Mapping basis**")
            labels = {"wazuh_native": "Wazuh-native (reference)", "curated": "curated (reference)",
                      "no_adversary_behaviour": "no adversary behaviour (reference)",
                      "in_alert_only": "carried by the alert, not reviewed", "unknown": "unknown alert type: unmapped"}
            hbar(view["basis"].map(labels).value_counts(), TIER_COLOURS["low"])
    unk = sessions.read_parquet(sid, "unknown_templates.parquet")
    with st.container(border=True):
        st.markdown(f"**Unknown alert types ({len(unk)})** · kept for analyst review; no mapping is invented for them")
        if len(unk):
            n = view[~view["known_template"]].groupby("template_id").size()
            st.dataframe(pd.DataFrame({"alert type": unk["semantic_text"], "alerts": unk["template_uid"].map(n).fillna(0).astype(int),
                                       "closest known type": unk["nearest_known_title"],
                                       "similarity": unk["nearest_known_similarity"].round(2),
                                       "placed in cluster": unk["approx_cluster"].map(lambda c: f"Cluster {c}" if c >= 0 else "–"),
                                       "upload group": unk["upload_cluster"].map(lambda c: f"U{c}" if c > 0 else "–")}),
                         hide_index=True, width="stretch")
    with st.container(border=True):
        st.markdown("**Mapping justifications (reference alert types in this upload)**")
        just = view[view["known_template"]].groupby(["semantic_text", "basis", "technique_ids", "justification"]).size() \
            .rename("alerts").reset_index().sort_values("alerts", ascending=False)
        st.dataframe(just.rename(columns={"semantic_text": "alert type", "technique_ids": "ATT&CK"}), hide_index=True, width="stretch")


def tab_assistant(sid, view, alerts, res):
    up = cards.ollama_up()
    if not up:
        st.warning("Ollama is not running: answers need the local LLM. Matching alerts are still listed from the data.")
    history = st.session_state.setdefault(f"ask_{sid}", [])
    if not history:
        st.caption("Answers come from this upload only and cite alert or group IDs. Try: *Which source IP generated the "
                   "most critical alerts?* · *Are there signs of privilege escalation?* · *Which alerts are associated "
                   "with suspicious DNS activity?* · *Which alerts should I investigate first?*")
    for turn in history:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            render_turn(turn, view, expanded=False)
    question = st.chat_input("Ask about this upload ...", key=f"chat_{sid}")
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            if up:
                with st.spinner("Searching this upload and writing the answer (about a minute) ..."):
                    try:
                        turn = ask.answer(question, res, alerts)
                    except OSError as e:
                        turn = {"question": question, "answer": f"Ollama call failed: {e}", "keywords": [],
                                "matched_uids": [], "unsupported": []}
            else:
                words, patterns, matched = ask.match(question, res, alerts)
                turn = {"question": question, "answer": "_Ollama is not running; only the matching alerts are shown._",
                        "keywords": patterns or words, "matched_uids": matched["alert_uid"].tolist(), "unsupported": []}
            render_turn(turn, view, expanded=True)
        history.append(turn)


def render_turn(turn, view, expanded):
    st.markdown(turn["answer"])
    if turn["unsupported"]:
        st.warning("Not found in the facts given to the model, verify: " + ", ".join(turn["unsupported"]))
    if turn["keywords"]:
        m = view[view["alert_uid"].isin(turn["matched_uids"])].sort_values("attack_log_odds", ascending=False, na_position="last")
        with st.expander(f"All {len(m):,} alerts matching {', '.join(turn['keywords'])} (complete list from the data)",
                         expanded=expanded and len(m) > 0):
            st.dataframe(tier_style(pd.DataFrame({"alert ID": m["alert_uid"], "time": m["time"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                                                  "tier": m["tier"], "attack prob.": m["p_attack"].round(3),
                                                  "group": m["group"], "source IP": m["srcip"], "title": m["display_title"]}).style),
                         hide_index=True, width="stretch", height=260)


def tab_export(sid, meta, alerts, res, saved_cards):
    st.caption("Exports contain model predictions, clearly labelled; they are not confirmed incidents.")
    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True):
        st.markdown("**Normalised alerts**")
        st.caption("Part A schema plus the source file and row of each alert.")
        st.download_button("Download CSV", alerts.to_csv(index=False).encode("utf-8"), f"{sid}_normalized.csv", "text/csv",
                           key=f"dl_norm_{sid}")
    with c2, st.container(border=True):
        st.markdown("**Predictions and severity**")
        st.caption("Tier, attack probability, phase probabilities, cluster, ATT&CK and reliability per alert.")
        st.download_button("Download CSV", report.predictions_csv(res, alerts), f"{sid}_predictions.csv", "text/csv",
                           key=f"dl_pred_{sid}")
    with c3, st.container(border=True):
        st.markdown("**Investigation report (PDF)**")
        st.caption(f"Includes {len(saved_cards)} AI summaries. Generate summaries on the Clusters tab first to include more.")
        if st.button("Build report", key=f"build_{sid}"):
            with st.spinner("Building the PDF ..."):
                st.session_state[f"pdf_{sid}"] = report.build(meta, res, alerts, saved_cards)
        if st.session_state.get(f"pdf_{sid}"):
            st.download_button("Download PDF", st.session_state[f"pdf_{sid}"], f"{sid}_investigation_report.pdf",
                               "application/pdf", key=f"dl_pdf_{sid}")


# ---------------------------------------------------------------- router

sid = st.session_state.get("upload_sid")
if sid is None:
    step_upload()
else:
    meta = sessions.load_meta(sid)
    status = meta.get("status")
    if status == "extracted":
        step_mapping(sid, meta)
    elif status == "normalized":
        step_review(sid, meta)
    elif status == "analyzed":
        investigation(sid, meta)
    else:
        st.warning("This session has no extracted records. Delete it from the sidebar and upload again.")
