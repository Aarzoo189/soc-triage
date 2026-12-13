"""Part D baselines - can ATT&CK techniques be assigned automatically?

Tests two automatic methods on the 16 templates whose Wazuh rule carries a native
MITRE mapping, and counts how often each recovers it. The query is the alert title
and Wazuh tags only: the MITRE words in Part B's embedding text are left out, so a
method cannot read the answer back. A hit is counted at the parent-technique level
(T1110.001 matches T1110).

  embedding - all-MiniLM-L6-v2 similarity between the alert and each technique's name
              (and name + first description paragraph); top-1 and top-3
  llm       - a local Ollama model picks a tactic (or 'none'), then a technique from
              that tactic's parent techniques; choices are constrained to valid ids

The LLM baselines need the Ollama server (http://localhost:11434) and skip any model
that is not installed.

Run:  python part_d_mitre_baselines.py      (after part_b_embed.py)
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import json
import re
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from common import ALERT_TEMPLATE_IDS, ALERTS_PARQUET, ATTACK_JSON, MITRE_BASELINES_CSV, TEMPLATES_CSV

EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODELS = ("mistral:7b", "llama3.2:3b", "qwen2.5:3b-instruct")
OLLAMA_URL = "http://localhost:11434/api/chat"
NONE = "none"


def load_attack():
    with open(ATTACK_JSON, encoding="utf-8") as f:
        objects = json.load(f)["objects"]
    tactics, techniques = {}, []
    for o in objects:
        if o.get("revoked") or o.get("x_mitre_deprecated"):
            continue
        if o["type"] == "x-mitre-tactic":
            tactics[o["x_mitre_shortname"]] = (o["name"], o["description"].split("\n")[0])
        elif o["type"] == "attack-pattern":
            desc = re.sub(r"\(Citation:[^)]*\)", "", o.get("description", ""))
            desc = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", desc)
            techniques.append({
                "id": next(r["external_id"] for r in o["external_references"]
                           if r.get("source_name") == "mitre-attack"),
                "name": o["name"], "first": desc.strip().split("\n")[0],
                "tactics": [p["phase_name"] for p in o.get("kill_chain_phases", [])],
                "sub": bool(o.get("x_mitre_is_subtechnique")),
            })
    return tactics, pd.DataFrame(techniques)


def evaluation_set():
    """The templates with native ids, with an example raw log for the LLM prompt."""
    templates = pd.read_csv(TEMPLATES_CSV, keep_default_na=False)
    alerts = pd.read_parquet(ALERTS_PARQUET, columns=["mitre_id", "raw_text"])
    alerts["template_id"] = np.load(ALERT_TEMPLATE_IDS)
    first = alerts.groupby("template_id").first()
    templates["native"] = first["mitre_id"].reindex(templates["template_id"]).fillna("").to_numpy()
    templates["raw"] = first["raw_text"].reindex(templates["template_id"]).fillna("").to_numpy()
    templates["query"] = templates["title"].str.strip() + templates["wazuh_groups"].map(
        lambda g: f" Tags: {g.replace('|', ', ')}." if g else "")
    return templates[templates["native"] != ""].reset_index(drop=True)


def parents(ids):
    return {i.split(".")[0] for i in ids}


def embedding_baselines(evalset, techniques):
    model = SentenceTransformer(EMBED_MODEL)
    q = model.encode(evalset["query"].tolist(), normalize_embeddings=True)
    rows = []
    for variant, docs in (("name", techniques["name"]),
                          ("name + first description paragraph", techniques["name"] + ": " + techniques["first"])):
        sims = q @ model.encode(docs.tolist(), normalize_embeddings=True, batch_size=64).T
        order = np.argsort(-sims, axis=1)
        ids = techniques["id"].to_numpy()
        top1 = sum(ids[order[i, 0]].split(".")[0] in parents(evalset.at[i, "native"].split("|"))
                   for i in range(len(evalset)))
        top3 = sum(bool(parents(ids[order[i, :3]]) & parents(evalset.at[i, "native"].split("|")))
                   for i in range(len(evalset)))
        rows.append({"method": f"embedding ({EMBED_MODEL}, {variant})", "top1": top1, "top3": top3})
    return rows


def ollama_choice(model, prompt, options):
    body = {"model": model, "stream": False, "options": {"temperature": 0, "seed": 42},
            "format": {"type": "object", "properties": {"choice": {"type": "string", "enum": options}},
                       "required": ["choice"]},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(OLLAMA_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    reply = json.loads(urllib.request.urlopen(req, timeout=600).read())
    return json.loads(reply["message"]["content"])["choice"]


def llm_baseline(model, evalset, tactics, techniques):
    parent_by_tactic = {k: techniques[(~techniques["sub"]) & techniques["tactics"].map(lambda t: k in t)]
                        for k in tactics}
    tactic_list = "\n".join(f"- {k}: {name}. {desc}" for k, (name, desc) in tactics.items())
    hits, picks = 0, []
    for _, r in evalset.iterrows():
        alert = (f"Detector: {r['detector_source']}\nAlert title: {r['title']}\n"
                 f"Rule tags: {r['wazuh_groups'] or 'none'}\nExample raw log: {r['raw'][:400]}")
        tactic = ollama_choice(model, (
            f"You are a SOC analyst mapping security alerts to MITRE ATT&CK.\n\n{alert}\n\n"
            "Which ATT&CK tactic best describes the adversary behaviour this alert detects? If it is a "
            f"routine operational event with no adversary behaviour, answer '{NONE}'.\n\nTactics:\n"
            f"{tactic_list}\n\nAnswer with the tactic short name."), list(tactics) + [NONE])
        technique = NONE
        if tactic != NONE:
            cands = parent_by_tactic[tactic]
            listing = "\n".join(f"- {i}: {n}" for i, n in zip(cands["id"], cands["name"]))
            technique = ollama_choice(model, (
                f"You are a SOC analyst mapping security alerts to MITRE ATT&CK.\n\n{alert}\n\n"
                f"Tactic: {tactics[tactic][0]}. Which technique best matches this alert?\n\n{listing}\n\n"
                "Answer with the technique ID."), cands["id"].tolist())
        hits += technique in parents(r["native"].split("|"))
        picks.append(f"{r['title']} -> {technique}")
    return {"method": f"LLM two-step ({model}, Ollama)", "top1": hits, "top3": None, "picks": " || ".join(picks)}


def installed_models():
    try:
        tags = json.loads(urllib.request.urlopen("http://localhost:11434/api/tags", timeout=10).read())
    except (urllib.error.URLError, TimeoutError):
        return None
    return {m["name"] for m in tags["models"]}


def main():
    t0 = time.time()
    tactics, techniques = load_attack()
    evalset = evaluation_set()
    n = len(evalset)
    print(f"evaluation set: {n} templates with native Wazuh MITRE ids")

    rows = embedding_baselines(evalset, techniques)
    available = installed_models()
    if available is None:
        print("Ollama server not reachable: LLM baselines skipped")
    else:
        for model in LLM_MODELS:
            if model not in available:
                print(f"{model} not installed: skipped")
                continue
            rows.append(llm_baseline(model, evalset, tactics, techniques))
            print(f"{model} done ({time.time() - t0:.0f}s)")

    out = pd.DataFrame(rows)
    out.insert(1, "n", n)
    out.to_csv(MITRE_BASELINES_CSV, index=False)
    print(out[["method", "n", "top1", "top3"]].to_string(index=False))
    print(f"saved {MITRE_BASELINES_CSV} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
