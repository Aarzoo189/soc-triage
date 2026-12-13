"""Part E v2 - improved analyst cards, fairer baselines and an LLM comparison.

Conditions (34 groups each; the same retrieved facts as part_e_rag.py):
  v1 mistral              the existing cards (cluster_cards.json), not regenerated
  titles only (v1)        the existing no-retrieval cards: the model saw only alert titles
  facts-only (no LLM)     a deterministic card filled from the facts: shows what an LLM adds
  v2 mistral (PRIMARY)    v2 prompt: a triage checklist matched to the group's alert types, every
                          triage step must name a concrete IP, host, user or alert type from the
                          facts, attacks may never be listed as benign causes
  v2 mistral, no ATT&CK   v2 prompt without the ATT&CK knowledge block: what that retrieval adds
  v2 llama3.1:8b          v2 prompt, other local models (comparison only)
  v2 qwen2.5:7b

Automatic checks per card:
  ungrounded items    technique IDs, IPs and 3+ digit numbers not in the facts (part_e_rag.grounding)
  name mismatch       "T1110 (Password Guessing)": a technique name that is not the ID's own name
  mapped recall       share of the group's mapped techniques the card mentions
  triage specificity  share of triage steps naming an IP, host, user or alert-type word from the facts
  latency             seconds per card (cached cards excluded)

The primary condition is fixed in advance; the others are comparisons. Writes
soc_outputs/rag/v2/: cards_<condition>.json, comparison.csv, per_card.csv.

Run:  python part_e_cards_v2.py [--models mistral:7b,llama3.1:8b,qwen2.5:7b]
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from common import OLLAMA_URL, RAG_DIR, TEMPLATE_MITRE_CSV
from part_e_rag import (CARD_FIELDS, CARD_SCHEMA, CARDS_JSON, IP_RE, LLM_OPTIONS, RAG_RULES, TECH_RE, card_text,
                        build_context, cluster_facts, grounding, load_attack_knowledge, ungrounded_count)

OUT_DIR = os.path.join(RAG_DIR, "v2")
CACHE = os.path.join(OUT_DIR, "llm_cache_v2.json")
PRIMARY = "v2 mistral:7b"

INSTRUCTIONS_V2 = """You are assisting a SOC analyst who is triaging a group of similar security alerts.
Write an analyst card as JSON with these fields:
- title: a short name for this group of alerts (at most 8 words)
- summary: 2-3 sentences on what activity produces these alerts, using the counts, hosts and source IPs in CONTEXT
- attack_interpretation: 2-4 sentences on the ATT&CK techniques mapped in CONTEXT and why they apply, giving each technique ID with its exact name from CONTEXT; if CONTEXT maps no technique, say the alerts indicate no adversary behaviour and name none
- triage_steps: 3-5 concrete checks. EVERY step must name at least one specific IP address, host, user or alert type that appears in CONTEXT and say what to look for. Use the TRIAGE CHECKLIST below as a guide.
- benign_explanations: 1-3 sentences on legitimate activity that would produce exactly these alerts. Never list an attack (for example scanning, flooding or brute force by an attacker) as a benign cause."""

# deterministic checklists by alert family (matched on the group's template titles / rule groups)
CHECKLISTS = [
    (r"web server|apache|http|wp-|wordpress|joomla|cms|url", [
        "for the top source IPs, look at the requested paths and status codes: wordlist scans show many distinct paths with 404s",
        "check whether any request from those sources got a 2xx answer on login, admin or upload paths",
        "look for POST requests or new files under upload directories after the scanning"]),
    (r"login|authentication|pam|sshd|dovecot|password|brute", [
        "count failures per user and per source IP over time",
        "look for a successful login for the same user or source right after many failures",
        "check whether the source IPs are internal clients or unexpected hosts"]),
    (r"dns|domain", [
        "inspect the queried names: very long or random-looking labels can carry exfiltrated data",
        "count queries per client and per destination domain",
        "compare the domains with the organisation's own and well-known services"]),
    (r"sudo|root|uid|privilege|user_start|audit", [
        "check which commands were run and by which user",
        "look for access to credential files (/etc/shadow, /etc/passwd) or a working directory inside a web root",
        "trace how the session that ran the command was started"]),
    (r"tls|ssl|ids event|suricata|certificate|handshake|stun|tld", [
        "list the client-server pairs and ports involved and how often they recur",
        "check the protocol details (handshake, certificate, record) for the affected service",
        "compare with normal traffic of the same service"]),
    (r"aminer|new value|deviates|out of expected range|new characters|new event type", [
        "look at the new value the detector reported and the process or host it came from",
        "check whether the same new value repeats on other hosts or at other times"]),
]
ENTITY_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{4,}")
STOP = set("""about alerts alert check checks group these those their there which while where would could
should other analyst security events event logs log context source sources hosts host users user""".split())


def checklist(titles):
    text = " ".join(titles).lower()
    items = [i for pat, steps in CHECKLISTS if re.search(pat, text) for i in steps]
    return items or ["identify the hosts and sources involved and what changed compared with normal activity"]


def ollama(model, prompt, cache):
    key = hashlib.sha256(json.dumps([model, LLM_OPTIONS, prompt]).encode()).hexdigest()
    if key in cache:
        return cache[key]["card"], None
    body = {"model": model, "stream": False, "options": LLM_OPTIONS, "format": CARD_SCHEMA,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    for attempt in range(4):  # loading a model onto the GPU sometimes fails ("CUDA error: shared object
        try:                  # initialization failed") or returns an empty reply; a later attempt normally works
            reply = json.loads(urllib.request.urlopen(req, timeout=1800).read())
            card = json.loads(reply["message"]["content"])
            break
        except (urllib.error.HTTPError, json.JSONDecodeError, KeyError):
            if attempt == 3:
                raise
            time.sleep(15)
            t = time.time()   # latency counts the successful call only
    cache[key] = {"card": card, "seconds": time.time() - t}
    return card, time.time() - t


def name_mismatches(card, kb):
    out = []
    for tid, name in re.findall(r"(T\d{4}(?:\.\d{3})?)\s*\(([^)]{3,60})\)", card_text(card)):
        real = kb.get(tid, {}).get("name", "")
        if real and real.lower() not in name.lower() and name.lower() not in real.lower():
            out.append(f"{tid} called '{name}' (is '{real}')")
    return out


def specificity(card, context, titles):
    """Share of triage steps naming something concrete from the facts: an IP address, an
    identifier (host or user name: a word with a dot, dash, underscore or digit) or the first
    three words of one of the group's alert titles."""
    ips = set(IP_RE.findall(context))
    ids = {w.lower() for w in ENTITY_WORD_RE.findall(context)
           if any(c in w for c in ".-_") or any(c.isdigit() for c in w)} - STOP
    phrases = {" ".join(t.lower().rstrip(".").split()[:3]) for t in titles if len(t.split()) >= 3}
    steps = card.get("triage_steps") or []
    hits = 0
    for s in steps:
        low = s.lower()
        if (set(IP_RE.findall(s)) & ips or {w.lower() for w in ENTITY_WORD_RE.findall(s)} & ids
                or any(p in low for p in phrases)):
            hits += 1
    return hits / len(steps) if steps else 0.0


def facts_only_card(cluster, facts, members, titles):
    f = facts[cluster]
    tids = sorted({t for ids in members["technique_ids"] if ids for t in ids.split("|")})
    names = dict(zip(members["technique_ids"], members["technique_names"]))
    top_src = ", ".join(list(f["top_source_ips"])[:2]) if f["top_source_ips"] else "the listed hosts"
    return {
        "title": titles[0][:60] if titles else "Alert group",
        "summary": f"{f['alerts']:,} alerts from {len(members)} alert templates, seen {f['first_seen']} to {f['last_seen']}.",
        "attack_interpretation": ("Mapped ATT&CK techniques: " + ", ".join(tids) + ".") if tids else
                                 "No ATT&CK technique is mapped: the alerts indicate no adversary behaviour.",
        "triage_steps": [f"{s[0].upper()}{s[1:]} (start with {top_src})." for s in checklist(titles)[:4]],
        "benign_explanations": "Routine activity of the listed hosts and users can produce these alerts.",
    }


def evaluate(name, cluster, card, context, tids, titles, kb, seconds):
    g = grounding(card, context, tids)
    mism = name_mismatches(card, kb)
    return {"condition": name, "cluster": cluster, "ungrounded_items": ungrounded_count(g),
            "any_ungrounded": ungrounded_count(g) > 0, "name_mismatches": len(mism), "name_mismatch_detail": "; ".join(mism),
            "mapped_recall": g["mapped_techniques_mentioned"] / g["mapped_techniques"] if g["mapped_techniques"] else np.nan,
            "triage_specificity": specificity(card, context, titles), "fields_complete": g["fields_complete"],
            "seconds": seconds, "chars": len(card_text(card))}


def main(models):
    os.makedirs(OUT_DIR, exist_ok=True)
    templates = pd.read_csv(TEMPLATE_MITRE_CSV, keep_default_na=False)
    kb = load_attack_knowledge()
    facts, logs = cluster_facts()
    cache = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {}
    with open(CARDS_JSON, encoding="utf-8") as f:
        v1 = {c["cluster"]: c for c in json.load(f)}
    clusters = sorted(templates["cluster"].unique(), key=lambda c: -facts[int(c)]["alerts"])

    conditions = {}
    rows = []
    for i, cluster in enumerate(clusters, 1):
        cluster = int(cluster)
        context, tids, titles = build_context(cluster, templates, facts, logs, kb)
        members = templates[templates["cluster"] == cluster]
        hints = "\nTRIAGE CHECKLIST (guidance, not facts):\n" + "\n".join(f"- {h}" for h in checklist(titles))
        prompt = f"{INSTRUCTIONS_V2}\n\n{RAG_RULES}\n\nCONTEXT:\n{context}\n{hints}"
        no_kb_context = context.split("\nATT&CK KNOWLEDGE")[0] + "\nATT&CK KNOWLEDGE: not provided."
        no_kb_prompt = f"{INSTRUCTIONS_V2}\n\n{RAG_RULES}\n\nCONTEXT:\n{no_kb_context}\n{hints}"

        cards = {"v1 mistral:7b": (v1[cluster]["rag_card"], None),
                 "titles only (v1)": (v1[cluster]["no_retrieval_card"], None),
                 "facts-only (no LLM)": (facts_only_card(cluster, facts, members, titles), 0.0)}
        for model in models:
            card, sec = ollama(model, prompt, cache)
            g = grounding(card, context, tids)
            if ungrounded_count(g) or name_mismatches(card, kb):  # one repair, as in v1
                issues = [v for vals in json.loads(g["ungrounded_detail"]).values() for v in vals] + name_mismatches(card, kb)
                fixed, sec2 = ollama(model, prompt + "\n\nA previous draft contained these problems: " + "; ".join(issues)
                                     + ". Write the card again, copying values and technique names exactly from CONTEXT.", cache)
                if ungrounded_count(grounding(fixed, context, tids)) + len(name_mismatches(fixed, kb)) < \
                        ungrounded_count(g) + len(name_mismatches(card, kb)):
                    card = fixed
                sec = (sec or 0) + (sec2 or 0) if sec is not None or sec2 is not None else None
            cards[f"v2 {model}"] = (card, sec)
        if "mistral:7b" in models:
            cards["v2 mistral:7b, no ATT&CK knowledge"] = ollama("mistral:7b", no_kb_prompt, cache)
        for name, (card, sec) in cards.items():
            conditions.setdefault(name, []).append({"cluster": cluster, "card": card, "context": context})
            rows.append(evaluate(name, cluster, card, context, tids, titles, kb, sec))
        with open(CACHE, "w", encoding="utf-8") as f:
            json.dump(cache, f)
        print(f"[{i}/{len(clusters)}] cluster {cluster}", flush=True)

    per_card = pd.DataFrame(rows)
    per_card.to_csv(os.path.join(OUT_DIR, "per_card.csv"), index=False)
    comp = per_card.groupby("condition").agg(
        cards=("cluster", "size"), cards_with_ungrounded=("any_ungrounded", "sum"), ungrounded_items=("ungrounded_items", "sum"),
        name_mismatches=("name_mismatches", "sum"), mapped_recall=("mapped_recall", "mean"),
        triage_specificity=("triage_specificity", "mean"), fields_complete=("fields_complete", "mean"),
        median_seconds=("seconds", "median"), mean_chars=("chars", "mean")).reset_index()
    comp["primary"] = comp["condition"] == PRIMARY
    comp.to_csv(os.path.join(OUT_DIR, "comparison.csv"), index=False)
    for name, items in conditions.items():
        safe = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        with open(os.path.join(OUT_DIR, f"cards_{safe}.json"), "w", encoding="utf-8") as f:
            json.dump(items, f, indent=1)
    pd.set_option("display.width", 250)
    print(comp.round(3).to_string(index=False))


if __name__ == "__main__":
    arg = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--models=")), None)
    main(arg.split(",") if arg else ["mistral:7b", "llama3.1:8b", "qwen2.5:7b"])
