"""SOC triage analyst dashboard (Streamlit).

Reads the pipeline outputs in soc_outputs and shows four research pages:
  Overview      - volume over time, severity tiers, clusters and sources to look at first
  Alert queue   - individual alerts by tier and attack probability, with details
  Clusters      - one cluster's analyst card, ATT&CK profile, templates and tiers
  Ask           - free-text questions answered from the Part E index (needs Ollama)
plus Upload & Analyze (upload_page.py): the analyst's own CSV/PDF files, analysed with the
trained models in isolated sessions that never mix with the research data.

Severity values are the out-of-environment predictions from Part F: each alert was
scored by a model that never saw its environment. The ground-truth attack phase is
hidden unless "Evaluation mode" is switched on in the sidebar.

Run:  run_dashboard.bat   (or: python -m streamlit run dashboard.py)
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import json
import os
import urllib.request
from functools import lru_cache

import altair as alt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

from alert_names import display_titles, rule_names
from common import (ALERT_CLUSTER_LABELS, ALERT_TEMPLATE_IDS, ALERTS_PARQUET, CLUSTER_MITRE_CSV,
                    ACTIVE_SEVERITY_DIR, OLLAMA_URL, RAG_DIR, REFINED_LABELS_PARQUET, SEVERITY_DIR,
                    TEMPLATE_MITRE_CSV)

TIERS = ["low", "medium", "high", "critical"]
TIER_COLOURS = {"low": "#8B949E", "medium": "#4E8FD1", "high": "#E0A030", "critical": "#E5534B"}
TIER_BADGE = {"low": "gray", "medium": "blue", "high": "orange", "critical": "red"}
TIER_MEANING = {
    "critical": "confident attack at the objective stage",
    "high": "confident attack at the foothold stage",
    "medium": "possible attack (scanning tops out here)",
    "low": "no attack signal",
}
QUEUE_ROWS = 500
BURST_COLUMNS = {
    "src_count_60s": "From this source, last minute",
    "src_count_1h": "From this source, last hour",
    "src_distinct_templates": "Alert types from this source so far",
    "src_seconds_since_first": "Seconds since source first seen",
    "tpl_count_10min": "This alert type, last 10 min",
    "host_count_10min": "On this host, last 10 min",
}

st.set_page_config(page_title="SOC Triage", page_icon=":material/shield:", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 2.2rem; padding-bottom: 2rem;}
  [data-testid="stMetricValue"] {font-size: 1.7rem;}
  [data-testid="stMetricLabel"] p {font-size: 0.8rem; letter-spacing: .04em; text-transform: uppercase; opacity: .75;}
  .tier-dot {display:inline-block; width:.65rem; height:.65rem; border-radius:50%; margin-right:.4rem;}
  .muted {opacity:.7; font-size:.85rem;}
  pre code {white-space: pre-wrap !important;}
  .stat {padding:.2rem 0 .6rem 0;}
  .stat .lbl {font-size:.75rem; opacity:.65; text-transform:uppercase; letter-spacing:.04em;}
  .stat .val {font-size:1.25rem; font-weight:600; overflow-wrap:anywhere;}
  .kv {display:grid; grid-template-columns: 1fr auto; gap:.25rem 1rem; font-size:.9rem;}
  .kv .k {opacity:.7;} .kv .v {font-weight:600; text-align:right;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data

@st.cache_resource(show_spinner="Loading 2.66 million alerts ...")
def load_data():
    cols = ["alert_uid", "scenario", "timestamp_epoch", "title", "detector_source", "srcip", "dstip",
            "host_ip", "severity_level", "attack_phase"]
    alerts = pd.read_parquet(ALERTS_PARQUET, columns=cols)
    sev = pd.read_parquet(os.path.join(ACTIVE_SEVERITY_DIR, "alert_severity.parquet"))
    assert (sev["alert_uid"].to_numpy() == alerts["alert_uid"].to_numpy()).all(), "severity rows out of order"
    burst = pd.read_parquet(os.path.join(ACTIVE_SEVERITY_DIR, "features.parquet"), columns=list(BURST_COLUMNS))
    if os.path.exists(REFINED_LABELS_PARQUET):  # evaluation mode shows both label sets
        burst["refined_phase"] = pd.read_parquet(REFINED_LABELS_PARQUET, columns=["phase_refined"])["phase_refined"].to_numpy()

    df = pd.concat([alerts, sev.drop(columns=["alert_uid", "scenario"]), burst], axis=1)
    df["template_id"] = np.load(ALERT_TEMPLATE_IDS)
    df["cluster"] = np.load(ALERT_CLUSTER_LABELS)
    df["time"] = pd.to_datetime(df["timestamp_epoch"], unit="s", utc=True)
    df["day"] = df["time"].dt.floor("D").dt.tz_localize(None)
    df["tier"] = pd.Categorical(df["tier"], categories=TIERS, ordered=True)
    for c in ["scenario", "title", "detector_source", "srcip", "host_ip", "attack_phase", "predicted_phase", "refined_phase"]:
        if c not in df:
            continue
        df[c] = df[c].astype("category")

    templates = pd.read_csv(TEMPLATE_MITRE_CSV, keep_default_na=False).set_index("template_id")
    # generic Wazuh IDS titles get their Suricata rule name (display only)
    templates["display_title"] = display_titles(templates["title"], templates["signature"], rule_names(templates))
    by_id = templates["display_title"].reindex(np.arange(templates.index.max() + 1)).to_numpy()
    df["display_title"] = pd.Categorical(by_id[df["template_id"].to_numpy()])
    profiles = pd.read_csv(CLUSTER_MITRE_CSV, keep_default_na=False)
    profiles["cluster"] = profiles["cluster"].replace("NOISE", "-1").astype(int)
    with open(os.path.join(RAG_DIR, "cluster_cards.json"), encoding="utf-8") as f:
        cards = {c["cluster"]: c for c in json.load(f)}
    return df, templates, profiles.set_index("cluster"), cards


@lru_cache(maxsize=4)
def _row_group_raw(group):
    return pq.ParquetFile(ALERTS_PARQUET).read_row_group(group, columns=["raw_text"]).column(0).to_pylist()


@st.cache_resource
def _row_group_starts():
    meta = pq.ParquetFile(ALERTS_PARQUET).metadata
    return np.cumsum([0] + [meta.row_group(i).num_rows for i in range(meta.num_row_groups)])


def raw_log(row):
    """Raw log text of one alert, read on demand (the full column would cost gigabytes)."""
    starts = _row_group_starts()
    group = int(np.searchsorted(starts, row, side="right") - 1)
    return _row_group_raw(group)[row - starts[group]]


# ---------------------------------------------------------------- helpers

def cluster_label(cluster):
    return "Unclustered" if cluster == -1 else f"Cluster {cluster}"


def cluster_name(cluster):
    card = cards.get(int(cluster))
    return f"{cluster_label(cluster)}: {card['rag_card']['title']}" if card else cluster_label(cluster)


def compact(n):
    return f"{n / 1e6:.2f} M" if n >= 1e6 else f"{n / 1e3:.1f} k" if n >= 1e4 else f"{n:,}"


def stat(col, label, value):
    col.markdown(f"<div class='stat'><div class='lbl'>{label}</div><div class='val'>{value}</div></div>",
                 unsafe_allow_html=True)


def pretty(phase):
    return str(phase).replace("_", " ")


def badge(tier):
    return f":{TIER_BADGE[tier]}-badge[{tier.upper()}]"


def show(v):
    return "–" if v is None or (not isinstance(v, str) and pd.isna(v)) or v == "nan" else v


def tier_style(styler, column="tier"):
    return styler.map(lambda v: f"color: {TIER_COLOURS.get(v, 'inherit')}; font-weight: 600", subset=[column])


def daily_tier_chart(data, tiers, height=260):
    per_day = (data[data["tier"].isin(tiers)].groupby(["day", "tier"], observed=False).size()
               .rename("alerts").reset_index())
    per_day = per_day[per_day["tier"].isin(tiers)]
    chart = alt.Chart(per_day, height=height).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("day:T", title=None, axis=alt.Axis(format="%d %b", labelAngle=0)),
        y=alt.Y("sum(alerts):Q", title="alerts", scale=alt.Scale(domainMin=0)),
        color=alt.Color("tier:N", scale=alt.Scale(domain=tiers, range=[TIER_COLOURS[t] for t in tiers]),
                        sort=tiers, legend=alt.Legend(orient="top", title=None)),
        order=alt.Order("tier_rank:Q"),
        tooltip=[alt.Tooltip("day:T", format="%d %b %Y"), "tier:N", alt.Tooltip("alerts:Q", format=",")],
    ).transform_calculate(tier_rank=f"indexof({json.dumps(tiers)}, datum.tier)")
    st.altair_chart(chart, width="stretch")


def hbar(series, colour, height=None, value_format=","):
    data = series.rename("value").rename_axis("label").reset_index()
    height = height or max(60, 26 * len(data))
    base = alt.Chart(data, height=height).encode(
        y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("value:Q", title=None, axis=None, scale=alt.Scale(domainMin=0)))
    bars = base.mark_bar(color=colour, cornerRadiusEnd=2)
    text = base.mark_text(align="left", dx=4, color="#C9D1D9").encode(text=alt.Text("value:Q", format=value_format))
    st.altair_chart((bars + text).configure_view(stroke=None), width="stretch")


# ---------------------------------------------------------------- shared state and sidebar (research pages)

def research_state():
    """Loads the research data and draws its sidebar filters; sets the globals the research pages use."""
    global df, templates, profiles, cards, scenarios, chosen, evaluation, view, scope
    df, templates, profiles, cards = load_data()
    scenarios = sorted(df["scenario"].cat.categories)
    days = (df["day"].min().date(), df["day"].max().date())

    with st.sidebar:
        st.markdown("### :material/shield: SOC Triage")
        st.caption("AIT Alert Data Set · Wazuh, Suricata, AMiner")
        chosen = st.multiselect("Environments", scenarios, placeholder="All environments")
        date_range = st.date_input("Dates (UTC)", value=days, min_value=days[0], max_value=days[1])
        st.divider()
        st.markdown("**Severity tiers**")
        for t in TIERS[::-1]:
            st.markdown(f"<span class='tier-dot' style='background:{TIER_COLOURS[t]}'></span>**{t.capitalize()}** "
                        f"<span class='muted'>{TIER_MEANING[t]}</span>", unsafe_allow_html=True)
        st.divider()
        evaluation = st.toggle("Evaluation mode", value=False, help="Show the ground-truth attack phase next to "
                               "predictions. A real SOC would not have these labels.")
        st.caption("Scores come from a model that never saw the alert's environment (leave-one-environment-out). "
                   + ("Model: v2, 50 features, trained on refined labels." if ACTIVE_SEVERITY_DIR != SEVERITY_DIR
                      else "Model: v1, 28 features."))

    mask = df["scenario"].isin(chosen) if chosen else pd.Series(True, index=df.index)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        lo, hi = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        mask = mask & (df["day"] >= lo) & (df["day"] <= hi)
    view = df[mask]
    scope = (f"{len(chosen) if chosen else len(scenarios)} environments · "
             f"{view['day'].min():%d %b} – {view['day'].max():%d %b %Y} · {compact(len(view))} alerts" if len(view) else
             "no alerts match the filters")


def page_header(title, subtitle):
    st.markdown(f"## {title}")
    st.caption(f"{subtitle} · {scope}")


# ---------------------------------------------------------------- pages

def overview():
    page_header("Overview", "Where to look first")
    counts = view["tier"].value_counts().reindex(TIERS, fill_value=0)
    cols = st.columns(5)
    with cols[0].container(border=True):
        st.metric("All alerts", compact(len(view)))
    for col, tier in zip(cols[1:], TIERS[::-1]):
        with col.container(border=True):
            share = counts[tier] / max(len(view), 1)
            st.metric(f"{tier}", compact(int(counts[tier])))
            st.markdown(f"<span class='tier-dot' style='background:{TIER_COLOURS[tier]}'></span>"
                        f"<span class='muted'>{share:.2%} of alerts</span>", unsafe_allow_html=True)

    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        st.markdown("**High and critical alerts per day**")
        daily_tier_chart(view, ["high", "critical"])
    with right, st.container(border=True):
        st.markdown("**Predicted attack phase of high and critical alerts**")
        top = view[view["tier"].isin(["high", "critical"])]
        hbar(top["predicted_phase"].value_counts().loc[lambda s: s > 0].head(8), TIER_COLOURS["high"], height=240)

    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        st.markdown("**Clusters to look at first**")
        g = view.groupby("cluster", observed=True)
        table = pd.DataFrame({
            "cluster": [cluster_name(c) for c in g.size().index],
            "alerts": g.size().to_numpy(),
            "critical": g["tier"].apply(lambda t: int((t == "critical").sum())).to_numpy(),
            "high": g["tier"].apply(lambda t: int((t == "high").sum())).to_numpy(),
            "ATT&CK": [profiles["top_techniques"].get(c, "") or "none mapped" for c in g.size().index],
        }).sort_values(["critical", "high", "alerts"], ascending=False)
        st.dataframe(table, hide_index=True, width="stretch", height=320,
                     column_config={"alerts": st.column_config.NumberColumn(format="%d"),
                                    "critical": st.column_config.ProgressColumn(format="%d", min_value=0,
                                                                                max_value=int(table["critical"].max() or 1)),
                                    "high": st.column_config.ProgressColumn(format="%d", min_value=0,
                                                                            max_value=int(table["high"].max() or 1))})
    with right, st.container(border=True):
        st.markdown("**Source IPs with the most high and critical alerts**")
        src = top["srcip"].value_counts().loc[lambda s: s > 0].head(8)
        if len(src):
            hbar(src, TIER_COLOURS["critical"], height=240)
        else:
            st.caption("No source IP on these alerts.")

    with st.expander("All alerts per day, every tier"):
        st.caption("Medium is dominated by web scanning, which the tier rules cap at medium.")
        daily_tier_chart(view, TIERS)

    if evaluation:
        with st.container(border=True):
            st.markdown("**Evaluation mode: tier by true attack phase**")
            phase = view["attack_phase"].astype(str).str.split("|").str[0].rename("true phase")
            st.dataframe(pd.crosstab(phase, view["tier"]).reindex(columns=TIERS, fill_value=0), width="stretch")


def alert_queue():
    page_header("Alert queue", "Highest tier and attack probability first")
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([2, 2, 3, 2])
        tiers = c1.multiselect("Tier", TIERS[::-1], default=["critical", "high"])
        phases = c2.multiselect("Predicted phase", sorted(view["predicted_phase"].cat.categories),
                                placeholder="Any phase")
        clusters = c3.multiselect("Cluster", sorted(view["cluster"].unique()), format_func=cluster_name,
                                  placeholder="Any cluster")
        ip = c4.text_input("Source IP", placeholder="contains ...")

    q = view[view["tier"].isin(tiers)] if tiers else view
    if phases:
        q = q[q["predicted_phase"].isin(phases)]
    if clusters:
        q = q[q["cluster"].isin(clusters)]
    if ip:
        q = q[q["srcip"].astype(str).str.contains(ip, regex=False, na=False)]
    q = q.sort_values(["tier", "attack_log_odds"], ascending=[False, False])
    shown = q.head(QUEUE_ROWS)
    st.caption(f"{len(q):,} matching alerts · showing the top {len(shown)} · select a row for details")

    table = pd.DataFrame({
        "tier": shown["tier"].astype(str), "attack prob.": shown["p_attack"],
        "predicted phase": shown["predicted_phase"].astype(str), "title": shown["display_title"].astype(str),
        "time (UTC)": shown["time"].dt.strftime("%d %b %H:%M:%S"), "environment": shown["scenario"].astype(str),
        "source IP": shown["srcip"].astype(str).replace("nan", "–"), "cluster": shown["cluster"].map(cluster_label),
    })
    if evaluation:
        table["true phase"] = shown["attack_phase"].astype(str)
        if "refined_phase" in shown:
            table["refined phase"] = shown["refined_phase"].astype(str)
    event = st.dataframe(tier_style(table.style), hide_index=True, width="stretch", height=380,
                         on_select="rerun", selection_mode="single-row", key="queue",
                         column_config={"attack prob.": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
                                        "title": st.column_config.TextColumn(width="large")})
    rows = event.selection.rows if event and event.selection else []
    if not rows:
        return
    alert_detail(shown.iloc[rows[0]], int(shown.index[rows[0]]))


def alert_detail(a, row):
    t = templates.loc[int(a["template_id"])]
    with st.container(border=True):
        st.markdown(f"{badge(str(a['tier']))} &nbsp; **{a['display_title']}**")
        st.caption(f"{a['time']:%d %b %Y %H:%M:%S} UTC · {a['scenario']} · {a['detector_source']} · "
                   f"{cluster_name(a['cluster'])}")
        m = st.columns(4)
        stat(m[0], "Attack probability", f"{a['p_attack']:.3f}")
        stat(m[1], "Predicted phase", pretty(a["predicted_phase"]))
        stat(m[2], "Severity score", f"{a['severity']:.2f}")
        stat(m[3], "Wazuh rule level", "–" if pd.isna(a["severity_level"]) else int(a["severity_level"]))

        left, right = st.columns([3, 2])
        with left:
            st.markdown(f"**Source** {show(a['srcip'])} &nbsp;→&nbsp; **destination** {show(a['dstip'])} "
                        f"&nbsp;·&nbsp; **host** {show(a['host_ip'])}")
            techniques = t["technique_ids"].replace("|", ", ") or "none"
            st.markdown(f"**ATT&CK** {techniques} &nbsp;<span class='muted'>({t['basis']})</span>",
                        unsafe_allow_html=True)
            st.caption(t["justification"])
            st.markdown("**Raw log**")
            st.code(raw_log(row) or "(no raw log)", language=None)
            if evaluation:
                refined = f" · refined label: **{a['refined_phase']}**" if "refined_phase" in a.index else ""
                st.info(f"True phase (evaluation only): **{a['attack_phase']}**{refined}")
        with right:
            st.markdown("**Phase probabilities**")
            probs = pd.Series({pretty(c[2:]): float(a[c]) for c in a.index if c.startswith("p_") and c not in ("p_attack", "p_attack_calibrated")})
            hbar(probs.sort_values(ascending=False).head(5), TIER_COLOURS["medium"], value_format=".3f")
            st.markdown("**Context behind the score**")
            rows = "".join(f"<div class='k'>{label}</div><div class='v'>{'–' if pd.isna(a[col]) else f'{int(a[col]):,}'}</div>"
                           for col, label in BURST_COLUMNS.items())
            st.markdown(f"<div class='kv'>{rows}</div>", unsafe_allow_html=True)
            if pd.isna(a["src_count_60s"]):
                st.caption("No source IP on this alert, so the source-based context is empty.")


def cluster_page():
    page_header("Clusters", "Analyst cards written by a local LLM from retrieved facts")
    order = df["cluster"].value_counts().index.tolist()
    cluster = st.selectbox("Cluster", order, format_func=cluster_name)
    sub = view[view["cluster"] == cluster]
    card = cards.get(int(cluster))

    cols = st.columns(4)
    for col, (label, value) in zip(cols, [
            ("Alerts", compact(len(sub))),
            ("Templates", int((templates["cluster"] == cluster).sum())),
            ("High + critical", compact(int(sub["tier"].isin(["high", "critical"]).sum()))),
            ("Mean attack probability", f"{sub['p_attack'].mean():.2f}" if len(sub) else "–")]):
        with col.container(border=True):
            st.metric(label, value)

    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        if card:
            rc = card["rag_card"]
            status = {"passed": ":green-badge[grounding check passed]",
                      "repaired": ":orange-badge[grounding check: repaired]",
                      "failed": ":red-badge[grounding check failed: verify]"}[card["grounding_status"]]
            st.markdown(f"#### {rc['title']}")
            st.markdown(status)
            st.write(rc["summary"])
            st.markdown("**ATT&CK interpretation**")
            st.write(rc["attack_interpretation"])
            st.markdown("**Triage steps**")
            st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(rc["triage_steps"], 1)))
            st.markdown("**Likely benign causes**")
            st.write(rc["benign_explanations"])
    with right:
        with st.container(border=True):
            st.markdown("**ATT&CK profile**")
            if cluster in profiles.index and profiles.loc[cluster, "top_techniques"]:
                for item in profiles.loc[cluster, "top_techniques"].split("; "):
                    st.markdown(f":blue-badge[{item}]")
                st.caption(f"Tactics: {profiles.loc[cluster, 'tactics']}")
            else:
                st.caption("No ATT&CK technique mapped: no adversary behaviour.")
        with st.container(border=True):
            st.markdown("**Severity tiers**")
            counts = sub["tier"].value_counts().reindex(TIERS, fill_value=0).rename("alerts").reset_index()
            st.altair_chart(alt.Chart(counts, height=170).mark_bar(cornerRadiusEnd=2).encode(
                y=alt.Y("tier:N", sort=TIERS[::-1], title=None),
                x=alt.X("alerts:Q", title=None, scale=alt.Scale(domainMin=0)),
                color=alt.Color("tier:N", scale=alt.Scale(domain=TIERS, range=list(TIER_COLOURS.values())), legend=None),
                tooltip=["tier:N", alt.Tooltip("alerts:Q", format=",")]), width="stretch")

    with st.container(border=True):
        st.markdown("**Alerts per day**")
        daily_tier_chart(sub, TIERS, height=200)
    with st.container(border=True):
        st.markdown("**Templates in this cluster**")
        tpl = templates[templates["cluster"] == cluster].sort_values("n_alerts", ascending=False)
        st.dataframe(tpl[["display_title", "n_alerts", "technique_ids", "basis", "justification", "signature", "detector_source"]]
                     .rename(columns={"display_title": "title", "n_alerts": "alerts", "technique_ids": "ATT&CK",
                                      "detector_source": "detector"}),
                     hide_index=True, width="stretch")


def ask_page():
    page_header("Ask", "Questions answered from the analyst cards and ATT&CK (needs Ollama)")
    try:
        urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3)
        ollama_up = True
    except OSError:
        ollama_up = False
        st.warning("Ollama is not running. Start the Ollama app to ask questions.")

    history = st.session_state.setdefault("ask_history", [])
    if not history:
        st.caption("Try: *Which clusters involve DNS?* · *Which clusters involve SSH or sudo?* · "
                   "*What should I check first for web scanning alerts?*")
    for turn in history:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            render_answer(turn, expanded=False)

    question = st.chat_input("Ask about the alert clusters ...", disabled=not ollama_up)
    if question:
        with st.chat_message("user"):
            st.write(question)
        from part_e_ask import answer, retrieve
        with st.chat_message("assistant"):
            with st.spinner("Retrieving and writing the answer (about a minute) ..."):
                words, matched, detailed = retrieve(question)
                turn = {"question": question, "words": words, "answer": answer(question, matched, detailed),
                        "matched": [{"group": c["group"], "alerts": c["alerts"], "title": c["title"],
                                     "ATT&CK": c["techniques"]} for c in sorted(matched, key=lambda c: -c["alerts"])],
                        "sources": [c["group"] for c in detailed]}
            render_answer(turn, expanded=True)
        history.append(turn)


def render_answer(turn, expanded):
    st.markdown(turn["answer"])
    if turn["matched"]:
        with st.expander(f"All {len(turn['matched'])} groups whose alerts mention "
                         f"{', '.join(turn['words'])} (complete list from the index)", expanded=expanded):
            st.dataframe(pd.DataFrame(turn["matched"]), hide_index=True, width="stretch",
                         column_config={"alerts": st.column_config.NumberColumn(format="%d")})
    st.caption("Sources: " + ", ".join(turn["sources"]))


# A fresh clone has the trained models but not the 2.66 M research alerts: show uploads only until
# the pipeline has been run (README, "Rebuild everything").
RESEARCH_DATA = [ALERTS_PARQUET, ALERT_TEMPLATE_IDS, ALERT_CLUSTER_LABELS,
                 os.path.join(ACTIVE_SEVERITY_DIR, "alert_severity.parquet"),
                 os.path.join(ACTIVE_SEVERITY_DIR, "features.parquet")]
HAS_RESEARCH_DATA = all(os.path.exists(p) for p in RESEARCH_DATA)
research_pages = [
    st.Page(overview, title="Overview", icon=":material/dashboard:", default=True),
    st.Page(alert_queue, title="Alert queue", icon=":material/list_alt:", url_path="queue"),
    st.Page(cluster_page, title="Clusters", icon=":material/hub:", url_path="clusters"),
    st.Page(ask_page, title="Ask", icon=":material/forum:", url_path="ask"),
] if HAS_RESEARCH_DATA else []
upload_page = st.Page("upload_page.py", title="Upload & Analyze", icon=":material/upload_file:", url_path="upload",
                      default=not HAS_RESEARCH_DATA)
nav = st.navigation(research_pages + [upload_page], position="top")
if HAS_RESEARCH_DATA and nav != upload_page:  # analyst mode (uploads) never loads or shows the research data
    research_state()
nav.run()
