"""Part E - retrieval-augmented analyst cards with a local LLM.

For each cluster (and the unclustered set) this script retrieves
  * the cluster's facts: size, time span, hosts, source IPs, Wazuh levels,
  * its templates with their ATT&CK mapping and justification (Part D),
  * a few raw log lines per template,
  * the ATT&CK knowledge for each mapped technique: description, Linux detection
    analytics and mitigations (from the downloaded enterprise-attack.json),
and asks a local Ollama model to write an analyst card from those facts only.

The same cards are also generated WITHOUT retrieval (template titles only), and both
sets are checked for grounding: every technique ID, IP address and multi-digit number
a card states must appear in the retrieved context. A RAG card that fails is
regenerated once with the unsupported items named; if the retry also fails, the first
draft is kept and marked "failed" (grounding_status). attack_phase labels are never
shown to the model.

It also writes a small retrieval index (cards + technique documents, MiniLM vectors)
that part_e_ask.py uses for free-text analyst questions.

LLM replies are cached by prompt, so a re-run regenerates only cards whose inputs
changed. Needs the Ollama server and the model in RAG_MODEL.

Run:  python part_e_rag.py      (after part_d_mitre.py)
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from common import (ALERT_CLUSTER_LABELS, ALERT_TEMPLATE_IDS, ALERTS_PARQUET, ATTACK_JSON,
                    OLLAMA_URL, RAG_DIR, RAG_MODEL, TEMPLATE_MITRE_CSV)

LLM_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 6144, "num_predict": 700}
MAX_TEMPLATES_IN_CONTEXT = 10
LOGS_PER_TEMPLATE = 2
LOG_CHARS = 240
MAX_ANALYTICS = 2
MAX_MITIGATIONS = 3
EMBED_MODEL = "all-MiniLM-L6-v2"

CACHE_PATH = os.path.join(RAG_DIR, "llm_cache.json")
CARDS_JSON = os.path.join(RAG_DIR, "cluster_cards.json")
CARDS_MD = os.path.join(RAG_DIR, "cluster_cards.md")
GROUNDING_CSV = os.path.join(RAG_DIR, "grounding_eval.csv")
REPORT_JSON = os.path.join(RAG_DIR, "part_e_report.json")
KB_CHUNKS = os.path.join(RAG_DIR, "kb_chunks.json")
KB_EMBEDDINGS = os.path.join(RAG_DIR, "kb_embeddings.npy")

CARD_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "attack_interpretation": {"type": "string"},
        "triage_steps": {"type": "array", "items": {"type": "string"}},
        "benign_explanations": {"type": "string"},
    },
    "required": ["title", "summary", "attack_interpretation", "triage_steps", "benign_explanations"],
}
CARD_FIELDS = CARD_SCHEMA["required"]

INSTRUCTIONS = """You are assisting a SOC analyst who is triaging a group of similar security alerts.
Write an analyst card as JSON with these fields:
- title: a short name for this group of alerts (at most 8 words)
- summary: 2-3 sentences on what activity produces these alerts
- attack_interpretation: 2-4 sentences on the ATT&CK techniques mapped to this group and why they apply; if no technique is mapped, say the alerts indicate no adversary behaviour
- triage_steps: 3-5 concrete checks the analyst should make
- benign_explanations: 1-3 sentences on likely benign causes"""

RAG_RULES = """Use ONLY the facts in CONTEXT. Do not invent IP addresses, host names, counts, dates,
technique IDs or log content. Mention only technique IDs that appear in CONTEXT. If CONTEXT does
not say something, leave it out."""


# ---------------------------------------------------------------- ATT&CK knowledge

def clean(text):
    text = re.sub(r"\(Citation:[^)]*\)", "", text or "")
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\s+", " ", text).strip()


def shorten(text, limit):
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def load_attack_knowledge():
    """technique id -> {name, tactics, description, analytics[], mitigations[]}."""
    with open(ATTACK_JSON, encoding="utf-8") as f:
        objects = json.load(f)["objects"]
    by_id = {o["id"]: o for o in objects}
    ext_id = lambda o: next((r["external_id"] for r in o.get("external_references", [])
                             if r.get("source_name") == "mitre-attack"), None)
    active = lambda o: not o.get("revoked") and not o.get("x_mitre_deprecated")

    kb, stix_to_tid = {}, {}
    for o in objects:
        if o["type"] == "attack-pattern" and active(o):
            tid = ext_id(o)
            stix_to_tid[o["id"]] = tid
            first_sentences = ". ".join(clean(o.get("description", "")).split(". ")[:3])
            kb[tid] = {"name": o["name"], "tactics": [p["phase_name"] for p in o.get("kill_chain_phases", [])],
                       "description": shorten(first_sentences, 600), "analytics": [], "mitigations": []}
    for r in objects:
        if r["type"] != "relationship" or r["target_ref"] not in stix_to_tid:
            continue
        src, tid = by_id.get(r["source_ref"]), stix_to_tid[r["target_ref"]]
        if not src or not active(src):
            continue
        if r["relationship_type"] == "mitigates" and src["type"] == "course-of-action":
            kb[tid]["mitigations"].append(f"{src['name']}: {shorten(clean(r.get('description') or src.get('description', '')), 220)}")
        elif r["relationship_type"] == "detects" and src["type"] == "x-mitre-detection-strategy":
            analytics = [by_id[a] for a in src.get("x_mitre_analytic_refs", []) if a in by_id]
            analytics.sort(key=lambda a: "Linux" not in a.get("x_mitre_platforms", []))
            for a in analytics:
                kb[tid]["analytics"].append(shorten(clean(a.get("description", "")), 300))
    for entry in kb.values():
        entry["analytics"] = entry["analytics"][:MAX_ANALYTICS]
        entry["mitigations"] = sorted(entry["mitigations"])[:MAX_MITIGATIONS]
    return kb


def technique_block(tid, kb):
    k = kb[tid]
    if not k["analytics"] and "." in tid:  # sub-technique without its own analytics: use the parent's
        k = {**k, "analytics": kb.get(tid.split(".")[0], {}).get("analytics", [])}
    lines = [f"{tid} {k['name']} (tactics: {', '.join(k['tactics'])})", f"  Description: {k['description']}"]
    lines += [f"  Detection: {a}" for a in k["analytics"]]
    lines += [f"  Mitigation: {m}" for m in k["mitigations"]]
    return "\n".join(lines)


# ---------------------------------------------------------------- cluster facts

def cluster_facts():
    """Per-cluster statistics and per-template sample logs from the alert table."""
    cols = ["timestamp_epoch", "host_name", "srcip", "severity_level", "scenario", "raw_text"]
    alerts = pd.read_parquet(ALERTS_PARQUET, columns=cols)
    alerts["template_id"] = np.load(ALERT_TEMPLATE_IDS)
    alerts["cluster"] = np.load(ALERT_CLUSTER_LABELS)

    facts = {}
    for cluster, g in alerts.drop(columns="raw_text").groupby("cluster"):
        ts = g["timestamp_epoch"].dropna()
        day = lambda x: datetime.fromtimestamp(x, tz=timezone.utc).strftime("%Y-%m-%d")
        levels = g["severity_level"].dropna()
        facts[int(cluster)] = {
            "alerts": len(g),
            "first_seen": day(ts.min()), "last_seen": day(ts.max()),
            "environments": int(g["scenario"].nunique()),
            "top_hosts": g["host_name"].value_counts().head(3).to_dict(),
            "distinct_source_ips": int(g["srcip"].nunique()),
            "top_source_ips": g["srcip"].value_counts().head(3).to_dict(),
            "wazuh_levels": (f"{int(levels.min())}-{int(levels.max())}" if len(levels) else None),
        }

    samples = (alerts[["template_id", "raw_text"]].dropna()
               .groupby("template_id").head(50)
               .drop_duplicates()
               .groupby("template_id").head(LOGS_PER_TEMPLATE))
    logs = {int(t): [shorten(re.sub(r"\s+", " ", x), LOG_CHARS) for x in g["raw_text"]]
            for t, g in samples.groupby("template_id")}
    return facts, logs


def build_context(cluster, templates, facts, logs, kb):
    f = facts[cluster]
    name = "the unclustered templates" if cluster == -1 else f"cluster {cluster}"
    members = templates[templates["cluster"] == cluster].sort_values("n_alerts", ascending=False)
    lines = [f"GROUP: {name}",
             f"Alerts: {f['alerts']:,} from {len(members)} alert templates, seen {f['first_seen']} to {f['last_seen']} "
             f"across {f['environments']} monitored environments."]
    if f["top_hosts"]:
        lines.append("Most frequent hosts: " + ", ".join(f"{h} ({n:,})" for h, n in f["top_hosts"].items()))
    if f["top_source_ips"]:
        lines.append(f"Distinct source IPs: {f['distinct_source_ips']:,}. Most frequent: "
                     + ", ".join(f"{ip} ({n:,})" for ip, n in f["top_source_ips"].items()))
    if f["wazuh_levels"]:
        lines.append(f"Wazuh rule levels: {f['wazuh_levels']} (0-15 scale).")

    lines.append("\nTEMPLATES (largest first):")
    shown = members.head(MAX_TEMPLATES_IN_CONTEXT)
    for _, t in shown.iterrows():
        mapping = (f"ATT&CK {t['technique_ids'].replace('|', ', ')} [{t['basis']}]" if t["technique_ids"]
                   else "no adversary behaviour [analyst judgement]")
        lines.append(f"- \"{t['title']}\"{' signature ' + t['signature'] if t['signature'] else ''} "
                     f"({t['detector_source']}, {t['n_alerts']:,} alerts): {mapping}. Reason: {t['justification']}")
        for log in logs.get(int(t["template_id"]), []):
            lines.append(f"    log: {log}")
    if len(members) > len(shown):
        lines.append(f"- ... and {len(members) - len(shown)} smaller templates.")

    tids = sorted({tid for ids in members["technique_ids"] if ids for tid in ids.split("|")})
    lines.append("\nATT&CK KNOWLEDGE:" if tids else "\nATT&CK KNOWLEDGE: no technique is mapped to this group.")
    lines += [technique_block(tid, kb) for tid in tids]
    return "\n".join(lines), tids, shown["title"].tolist()


# ---------------------------------------------------------------- LLM

def ollama_json(prompt, cache):
    key = hashlib.sha256(json.dumps([RAG_MODEL, LLM_OPTIONS, prompt]).encode()).hexdigest()
    if key in cache:
        return cache[key], True
    body = {"model": RAG_MODEL, "stream": False, "options": LLM_OPTIONS, "format": CARD_SCHEMA,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    reply = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    card = json.loads(reply["message"]["content"])
    cache[key] = card
    return card, False


def card_text(card):
    return " ".join([card.get("title", ""), card.get("summary", ""), card.get("attack_interpretation", ""),
                     " ".join(card.get("triage_steps", [])), card.get("benign_explanations", "")])


# ---------------------------------------------------------------- grounding

TECH_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
NUM_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")


def numbers_in(text):
    """Multi-digit or decimal numbers, commas removed (technique ids and IPs excluded)."""
    text = IP_RE.sub(" ", TECH_RE.sub(" ", text))
    out = set()
    for m in NUM_RE.findall(text):
        v = m.replace(",", "").rstrip(".")
        if len(v.replace(".", "")) >= 3 or "." in v:
            out.add(v)
    return out


def grounding(card, context, mapped):
    text = card_text(card)
    ids, ips, nums = set(TECH_RE.findall(text)), set(IP_RE.findall(text)), numbers_in(text)
    ctx_ids, ctx_ips, ctx_nums = set(TECH_RE.findall(context)), set(IP_RE.findall(context)), numbers_in(context)
    ungrounded = {
        "technique_ids": sorted(ids - ctx_ids),
        "ips": sorted(ips - ctx_ips),
        "numbers": sorted(nums - ctx_nums),
    }
    return {
        "claims_technique_ids": len(ids), "ungrounded_technique_ids": len(ungrounded["technique_ids"]),
        "claims_ips": len(ips), "ungrounded_ips": len(ungrounded["ips"]),
        "claims_numbers": len(nums), "ungrounded_numbers": len(ungrounded["numbers"]),
        "mapped_techniques_mentioned": len(set(mapped) & ids), "mapped_techniques": len(mapped),
        "ungrounded_detail": json.dumps(ungrounded),
        "fields_complete": all(card.get(f) for f in CARD_FIELDS),
    }


def ungrounded_count(result):
    return result["ungrounded_technique_ids"] + result["ungrounded_ips"] + result["ungrounded_numbers"]


# ---------------------------------------------------------------- outputs

def write_markdown(cards):
    lines = ["# Analyst cards", ""]
    for c in cards:
        card = c["rag_card"]
        lines += [f"## {c['group']}: {card['title']}", "",
                  f"*{c['alerts']:,} alerts · {c['templates']} templates · ATT&CK: "
                  f"{', '.join(c['mapped_techniques']) or 'none mapped'}*", ""]
        if c["grounding_status"] == "failed":
            lines += ["> **Warning:** this card states details that are not in its retrieved facts; "
                      "verify before use.", ""]
        lines += [
                  card["summary"], "", f"**ATT&CK interpretation.** {card['attack_interpretation']}", "",
                  "**Triage steps.**", ""]
        lines += [f"{i}. {s}" for i, s in enumerate(card["triage_steps"], 1)]
        lines += ["", f"**Likely benign causes.** {card['benign_explanations']}", ""]
    with open(CARDS_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def build_kb_index(cards, kb):
    """Chunks for part_e_ask.py: one per card (facts + text) and one per technique used."""
    from sentence_transformers import SentenceTransformer

    chunks = []
    for c in cards:
        techniques = ", ".join(f"{t} {kb[t]['name']}" for t in c["mapped_techniques"]) or "none mapped"
        chunks.append({
            "id": f"card:{c['cluster']}", "group": c["group"], "kind": "card",
            "title": c["rag_card"]["title"], "alerts": c["alerts"], "techniques": techniques,
            "text": f"{c['group']}: {card_text(c['rag_card'])}\n{c['context']}",
            # one line per group, so a question that needs a complete list can see every match
            "brief": (f"[{c['group']}] {c['rag_card']['title']}: {c['alerts']:,} alerts; ATT&CK: {techniques}. "
                      f"{c['rag_card']['summary']}"),
            # what keyword matching looks at: the group's own alerts and card, not the ATT&CK text
            "match_text": " ".join(c["titles"]) + " " + card_text(c["rag_card"]),
        })
    for tid in sorted({t for c in cards for t in c["mapped_techniques"]}):
        chunks.append({"id": f"technique:{tid}", "group": tid, "kind": "technique",
                       "text": technique_block(tid, kb)})
    model = SentenceTransformer(EMBED_MODEL)
    vectors = model.encode([ch["text"] for ch in chunks], normalize_embeddings=True)
    with open(KB_CHUNKS, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=1)
    np.save(KB_EMBEDDINGS, vectors.astype(np.float32))
    return len(chunks)


def main():
    t0 = time.time()
    os.makedirs(RAG_DIR, exist_ok=True)
    try:
        tags = json.loads(urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=10).read())
    except (urllib.error.URLError, TimeoutError) as e:
        raise SystemExit(f"Ollama server not reachable at {OLLAMA_URL} ({e}); start Ollama and re-run.")
    assert RAG_MODEL in {m["name"] for m in tags["models"]}, f"{RAG_MODEL} is not installed in Ollama"

    templates = pd.read_csv(TEMPLATE_MITRE_CSV, keep_default_na=False)
    kb = load_attack_knowledge()
    facts, logs = cluster_facts()
    cache = json.load(open(CACHE_PATH, encoding="utf-8")) if os.path.exists(CACHE_PATH) else {}

    clusters = sorted(templates["cluster"].unique(), key=lambda c: -facts[int(c)]["alerts"])
    cards, evals, fresh = [], [], 0
    for i, cluster in enumerate(clusters, 1):
        cluster = int(cluster)
        context, tids, titles = build_context(cluster, templates, facts, logs, kb)
        rag_prompt = f"{INSTRUCTIONS}\n\n{RAG_RULES}\n\nCONTEXT:\n{context}"
        base_prompt = (f"{INSTRUCTIONS}\n\nThe group contains alerts with these titles:\n"
                       + "\n".join(f"- {t}" for t in titles))
        first_card, hit1 = ollama_json(rag_prompt, cache)
        base_card, hit2 = ollama_json(base_prompt, cache)
        fresh += (not hit1) + (not hit2)

        # A card that states anything not in its context is regenerated once, told what
        # was unsupported; if the retry still fails, the card is kept but marked.
        first_eval = grounding(first_card, context, tids)
        rag_card, status = first_card, "passed"
        if ungrounded_count(first_eval):
            unsupported = ", ".join(v for vals in json.loads(first_eval["ungrounded_detail"]).values() for v in vals)
            retry_prompt = (f"{rag_prompt}\n\nA previous draft stated these items, which do NOT appear in CONTEXT: "
                            f"{unsupported}. Write the card again, using only values copied exactly from CONTEXT.")
            retry_card, hit3 = ollama_json(retry_prompt, cache)
            fresh += not hit3
            retry_ok = not ungrounded_count(grounding(retry_card, context, tids))
            rag_card, status = (retry_card, "repaired") if retry_ok else (first_card, "failed")
        if fresh:  # save as we go: a long first run can be resumed
            with open(CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(cache, f)

        group = "Unclustered templates" if cluster == -1 else f"Cluster {cluster}"
        cards.append({"cluster": cluster, "group": group, "alerts": facts[cluster]["alerts"],
                      "templates": int((templates["cluster"] == cluster).sum()),
                      "titles": titles, "mapped_techniques": tids,
                      "grounding_status": status, "rag_card": rag_card, "no_retrieval_card": base_card,
                      "context": context})
        evals.append({"cluster": cluster, "condition": "rag_first_draft", **first_eval})
        evals.append({"cluster": cluster, "condition": "rag_final", "grounding_status": status,
                      **grounding(rag_card, context, tids)})
        evals.append({"cluster": cluster, "condition": "no_retrieval", **grounding(base_card, context, tids)})
        print(f"[{i}/{len(clusters)}] {group}: {rag_card.get('title', '')} [{status}]  ({time.time() - t0:.0f}s)")

    with open(CARDS_JSON, "w", encoding="utf-8") as f:
        json.dump(cards, f, indent=1)
    write_markdown(cards)
    ev = pd.DataFrame(evals)
    ev.to_csv(GROUNDING_CSV, index=False)
    n_chunks = build_kb_index(cards, kb)

    summary = {}
    for condition, g in ev.groupby("condition"):
        bad_cols = ["ungrounded_technique_ids", "ungrounded_ips", "ungrounded_numbers"]
        claims = g[["claims_technique_ids", "claims_ips", "claims_numbers"]].sum()
        bad = g[bad_cols].sum()
        has_map = g[g["mapped_techniques"] > 0]
        summary[condition] = {
            "cards": len(g),
            "cards_with_any_ungrounded_claim": int((g[bad_cols].sum(axis=1) > 0).sum()),
            "technique_ids_stated": int(claims["claims_technique_ids"]),
            "technique_ids_ungrounded": int(bad["ungrounded_technique_ids"]),
            "ips_stated": int(claims["claims_ips"]), "ips_ungrounded": int(bad["ungrounded_ips"]),
            "numbers_stated": int(claims["claims_numbers"]), "numbers_ungrounded": int(bad["ungrounded_numbers"]),
            "mapped_technique_recall": float(has_map["mapped_techniques_mentioned"].sum()
                                             / max(has_map["mapped_techniques"].sum(), 1)),
            "cards_complete": int(g["fields_complete"].sum()),
        }
    statuses = pd.Series([c["grounding_status"] for c in cards]).value_counts().to_dict()
    report = {"model": RAG_MODEL, "options": LLM_OPTIONS, "groups": len(cards), "kb_chunks": n_chunks,
              "llm_calls_this_run": fresh, "grounding_status": statuses, "grounding": summary}
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n{len(cards)} cards ({statuses}), {fresh} new LLM calls, {n_chunks} retrieval chunks")
    print(pd.DataFrame(summary).to_string())
    print(f"saved to {RAG_DIR} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
