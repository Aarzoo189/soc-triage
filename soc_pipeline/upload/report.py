"""PDF investigation report for one upload session (fpdf2), plus the CSV exports."""

import os
from datetime import datetime, timezone

import pandas as pd
from fpdf import FPDF

from upload.enrich import group_label

FONT_DIR = r"C:\Windows\Fonts"
TIERS = ["critical", "high", "medium", "low", "not scored"]
TIER_RGB = {"critical": (229, 83, 75), "high": (224, 160, 48), "medium": (78, 143, 209), "low": (139, 148, 158),
            "not scored": (200, 200, 200)}
LIMITATIONS = [
    "Severity tiers, attack probabilities and attack phases are model predictions, not confirmed incidents. "
    "Every high or critical alert needs analyst verification.",
    "The severity model was trained on the AIT Alert Data Set (Wazuh, Suricata and AMiner alerts from 8 simulated "
    "environments). Alerts from other tools or networks are outside what it learned, and the tier thresholds "
    "(5% / 1% false-alarm budgets) were set on AIT benign traffic and may not hold on this network.",
    "Alert types not seen in training ('unknown templates') are scored without template, cluster or ATT&CK "
    "information; their predictions are marked 'reduced' reliability.",
    "Alerts without a timestamp are not scored: the model's burst features need a time for every alert.",
    "An ATT&CK mapping describes the behaviour an alert type can indicate. It is not proof that an attack "
    "happened or succeeded. Unknown alert types have no mapping; they are not classed as benign.",
    "Investigation summaries are written by a local LLM (Mistral 7B) from facts computed from this upload. A "
    "grounding check rejects technique IDs, IP addresses and numbers not present in those facts, but the "
    "reasoning can still be wrong; summaries marked 'failed' must be verified line by line.",
    "Data exfiltration over DNS (dnsteal in AIT) has no ATT&CK technique in the reference mapping and was "
    "detected near chance level in evaluation.",
]


class Report(FPDF):
    def __init__(self):
        super().__init__()
        if os.path.exists(os.path.join(FONT_DIR, "arial.ttf")):
            self.add_font("body", "", os.path.join(FONT_DIR, "arial.ttf"))
            self.add_font("body", "B", os.path.join(FONT_DIR, "arialbd.ttf"))
            self.fam = "body"
        else:
            self.fam = "Helvetica"
        self.set_auto_page_break(True, margin=15)

    def t(self, s):
        s = str(s)
        return s if self.fam == "body" else s.encode("latin-1", "replace").decode("latin-1")

    def footer(self):
        self.set_y(-12)
        self.set_font(self.fam, "", 8)
        self.set_text_color(120)
        self.cell(0, 8, self.t(f"SOC Triage - Upload & Analyze - model predictions, not confirmed incidents - page {self.page_no()}"),
                  align="C")
        self.set_text_color(0)

    def h1(self, s):
        self.set_font(self.fam, "B", 16)
        self.multi_cell(0, 9, self.t(s), new_x="LMARGIN", new_y="NEXT")

    def h2(self, s):
        self.ln(3)
        self.set_font(self.fam, "B", 12)
        self.set_text_color(40, 80, 140)
        self.multi_cell(0, 7, self.t(s), new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)

    def para(self, s, size=9.5, bold=False):
        self.set_font(self.fam, "B" if bold else "", size)
        self.multi_cell(0, 5, self.t(s), new_x="LMARGIN", new_y="NEXT")

    def grid(self, df, widths=None, size=7.5):
        self.set_font(self.fam, "", size)
        cols = list(df.columns)
        widths = widths or [self.epw / len(cols)] * len(cols)
        with FPDF.table(self, col_widths=widths, text_align="LEFT", line_height=4) as t:
            t.row([self.t(c) for c in cols])
            for _, r in df.iterrows():
                t.row([self.t("" if pd.isna(v) else v) for v in r])
        self.ln(2)

    def bars(self, counts):
        total = max(sum(counts.values()), 1)
        self.set_font(self.fam, "", 8.5)
        for tier, n in counts.items():
            y = self.get_y()
            self.cell(25, 5, self.t(tier))
            self.set_fill_color(*TIER_RGB[tier])
            self.rect(self.l_margin + 25, y + 1, max(0.5, 110 * n / total), 3.2, style="F")
            self.set_x(self.l_margin + 140)
            self.cell(0, 5, f"{n:,} ({n / total:.1%})", new_x="LMARGIN", new_y="NEXT")


def build(meta, res, alerts, cards):
    pdf = Report()
    pdf.add_page()
    pdf.h1("SOC investigation report")
    pdf.para(f"Upload session {meta['id']} - '{meta['name']}'")
    pdf.para(f"Report generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC; analysis run "
             f"{meta.get('analyzed', '-')}.", size=8.5)
    pdf.ln(1)
    pdf.set_fill_color(253, 243, 224)
    pdf.set_font(pdf.fam, "B", 9)
    pdf.multi_cell(0, 5.5, pdf.t("All severities, phases and summaries in this report are model predictions to help "
                                    "triage. None of them is a confirmed incident."), fill=True,
                   new_x="LMARGIN", new_y="NEXT")

    pdf.h2("1. Uploaded files")
    pdf.grid(pd.DataFrame([{"file": f["name"], "type": f["kind"], "size": f"{f['size'] / 1024:,.0f} KB",
                             "records extracted": f.get("records", "-"), "note": f.get("note", "")}
                            for f in meta.get("files", [])]), widths=[55, 15, 20, 25, 75])

    st = meta.get("stats", {})
    pdf.h2("2. Validation")
    pdf.grid(pd.DataFrame([
        {"measure": "Records extracted", "value": f"{st.get('extracted', 0):,}"},
        {"measure": "Exact duplicates removed", "value": f"{st.get('duplicates', 0):,}"},
        {"measure": "Invalid records (no title or raw log)", "value": f"{st.get('invalid', 0):,}"},
        {"measure": "Alerts analysed", "value": f"{len(res):,}"},
        {"measure": "Known alert types (templates)", "value": f"{res.loc[res['known_template'], 'semantic_text'].nunique():,}"},
        {"measure": "Unknown alert types", "value": f"{res.loc[~res['known_template'], 'semantic_text'].nunique():,}"},
        {"measure": "Alerts without a timestamp (not scored)", "value": f"{int((res['tier'] == 'not scored').sum()):,}"},
    ]), widths=[120, 70])
    for w in meta.get("warnings", []):
        pdf.para(f"- {w}", size=8.5)

    pdf.h2("3. Key findings")
    counts = {t: int((res["tier"] == t).sum()) for t in TIERS}
    crit, high = counts["critical"], counts["high"]
    top = res.sort_values("attack_log_odds", ascending=False, na_position="last")
    a = alerts.set_index("alert_uid")
    findings = [f"{crit:,} alerts were predicted critical and {high:,} high out of {len(res):,}."]
    hi = res[res["tier"].isin(["critical", "high"])]
    if len(hi):
        srcs = a.loc[hi["alert_uid"], "srcip"].dropna().value_counts().head(3)
        if len(srcs):
            findings.append("Most high/critical alerts come from " + ", ".join(f"{ip} ({n:,})" for ip, n in srcs.items()) + ".")
        phases = hi["predicted_phase"].value_counts().head(3)
        findings.append("Predicted attack phases among them: " + ", ".join(f"{p} ({n:,})" for p, n in phases.items()) + ".")
    unk = int((~res["known_template"]).sum())
    if unk:
        findings.append(f"{unk:,} alerts belong to alert types the models never saw; review them manually.")
    for f in findings:
        pdf.para(f"- {f}")

    pdf.h2("4. Severity distribution")
    pdf.bars(counts)

    pdf.h2("5. High- and critical-severity alerts")
    hi_rows = top[top["tier"].isin(["critical", "high"])].head(40)
    if len(hi_rows):
        pdf.grid(pd.DataFrame({
            "alert ID": hi_rows["alert_uid"].str[:24], "time (UTC)": pd.to_datetime(a.loc[hi_rows["alert_uid"], "timestamp_epoch"].to_numpy(), unit="s").strftime("%m-%d %H:%M:%S"),
            "tier": hi_rows["tier"], "attack p": hi_rows["p_attack"].map("{:.3f}".format),
            "phase": hi_rows["predicted_phase"], "source": a.loc[hi_rows["alert_uid"], "srcip"].fillna("-").to_numpy(),
            "title": a.loc[hi_rows["alert_uid"], "title"].fillna("").str[:60].to_numpy()}),
            widths=[30, 22, 15, 14, 24, 24, 61])
        if len(top[top["tier"].isin(["critical", "high"])]) > 40:
            pdf.para("Only the 40 highest-risk are listed; the predictions CSV has all of them.", size=8)
    else:
        pdf.para("No alert was predicted high or critical.")

    pdf.h2("6. Investigation groups (clusters)")
    pdf.para("Cluster N = Part C reference cluster; 'approx.' = new alert types placed in a reference cluster by "
             "similarity; U-groups = clusters found in this upload only (their numbers have no relation to Part C).",
             size=8)
    g = res.groupby("group")
    gt = pd.DataFrame({"group": [group_label(k) for k in g.size().index], "alerts": g.size().to_numpy(),
                       "critical": g["tier"].apply(lambda t: int((t == "critical").sum())).to_numpy(),
                       "high": g["tier"].apply(lambda t: int((t == "high").sum())).to_numpy(),
                       "ATT&CK": [", ".join(sorted(set("|".join(s["technique_ids"].fillna("")).split("|")) - {""})) or "-"
                                  for _, s in g]}).sort_values(["critical", "high", "alerts"], ascending=False)
    pdf.grid(gt.head(30), widths=[80, 20, 18, 18, 54])

    pdf.h2("7. ATT&CK mappings")
    pdf.para("A mapping is not proof of an attack. 'unknown' = alert type outside the reference mapping (not the same as "
             "'no adversary behaviour').", size=8)
    m = res.groupby(["basis", "technique_ids"], dropna=False).size().rename("alerts").reset_index()
    m["technique_ids"] = m["technique_ids"].replace("", "-")
    pdf.grid(m.sort_values("alerts", ascending=False).head(30), widths=[50, 90, 50])

    pdf.h2("8. AI investigation summaries")
    if not cards:
        pdf.para("No summaries were generated for this upload.")
    for key, c in cards.items():
        card = c["card"]
        pdf.para(f"{group_label(key)}: {card.get('title', '')}", size=10, bold=True)
        pdf.para(f"Grounding check: {c['grounding_status']}. Alerts: {c['evidence']['alerts']:,}; tiers: "
                 f"{c['evidence']['tiers']}.", size=8)
        pdf.para(card.get("summary", ""))
        pdf.para("ATT&CK: " + card.get("attack_interpretation", ""))
        pdf.para("Investigation steps:", bold=True)
        for i, s in enumerate(card.get("triage_steps", []), 1):
            pdf.para(f"  {i}. {s}")
        pdf.para("Possible benign explanations: " + card.get("benign_explanations", ""))
        pdf.para("Supporting alerts: " + ", ".join(c["evidence"]["alert_ids"]), size=8)
        pdf.ln(2)

    pdf.h2("9. Supporting evidence")
    pdf.para("Raw logs of the five highest-risk alerts (truncated):", size=8.5)
    for _, r in top.head(5).iterrows():
        pdf.para(f"[{r['alert_uid']}] {str(a.loc[r['alert_uid'], 'raw_text'])[:600]}", size=7.5)

    pdf.h2("10. Model limitations and warnings")
    for item in LIMITATIONS:
        pdf.para(f"- {item}", size=8.5)
    return bytes(pdf.output())


def predictions_csv(res, alerts):
    a = alerts.set_index("alert_uid").loc[res["alert_uid"]].reset_index()
    out = pd.concat([a[["alert_uid", "timestamp_iso", "title", "srcip", "dstip", "host_ip", "source_file", "source_ref"]],
                     res.drop(columns=["alert_uid", "semantic_text"])], axis=1)
    return out.to_csv(index=False).encode("utf-8")
