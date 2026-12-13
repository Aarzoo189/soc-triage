"""Part E - ask a free-text question about the alert clusters.

Retrieval is hybrid, over the index part_e_rag.py builds:
  * keyword matching: every group whose alerts or card contain a content word of the
    question (e.g. "DNS") is listed by its one-line brief, so questions that need a
    complete list ("which clusters involve DNS?") see every match;
  * similarity search: the most similar chunks (cards with their facts, ATT&CK
    techniques) are added in full for detail.
The local model answers from those sources only and cites them.

Run:  python part_e_ask.py "Which clusters involve DNS?"
"""

import common  # noqa: F401  (must come before numpy: sets the MKL threading layer)

import json
import re
import sys
import urllib.request

import numpy as np

from common import OLLAMA_URL, RAG_MODEL
from part_e_rag import EMBED_MODEL, KB_CHUNKS, KB_EMBEDDINGS

TOP_K = 3
CHUNK_CHARS = 2000
MAX_BRIEFS = 34

# Words too common in this domain to say which groups a question is about.
STOPWORDS = set("""
a about all also an and any are as at be been by can could do does for from has have how i in
is it its me more most my no not of on or our show should so than that the their them there
these they this those to was were what when where which while who why will with would you your
list give tell find many much each every between other into over
cluster clusters group groups alert alerts template templates technique techniques tactic tactics
att&ck attack attacks mitre map maps mapped mapping involve involves involving related relate
analyst triage card cards activity event events
""".split())


def keywords(question):
    words = re.findall(r"[a-z0-9][a-z0-9&._-]*", question.lower())
    return sorted({w.strip("._-") for w in words if len(w) >= 3 and w not in STOPWORDS})


def retrieve(question):
    from sentence_transformers import SentenceTransformer

    with open(KB_CHUNKS, encoding="utf-8") as f:
        chunks = json.load(f)
    vectors = np.load(KB_EMBEDDINGS)
    q = SentenceTransformer(EMBED_MODEL).encode([question], normalize_embeddings=True)[0]
    sims = vectors @ q
    detailed = [chunks[i] for i in np.argsort(-sims)[:TOP_K]]

    words = keywords(question)
    # a keyword matches the start of a word, so "ssh" also finds "sshd" and "scan" finds "scanning"
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\w*", re.I) if words else None
    matched = [c for c in chunks if c["kind"] == "card" and pattern and pattern.search(c["match_text"])]
    return words, matched[:MAX_BRIEFS], detailed


def answer(question, matched, detailed):
    parts = []
    if matched:
        parts.append("MATCHING GROUPS (complete list of groups whose alerts mention the question's keywords):\n"
                     + "\n".join(c["brief"] for c in matched))
    parts.append("DETAILS:\n" + "\n\n".join(f"[{c['group']}]\n{c['text'][:CHUNK_CHARS]}" for c in detailed))
    prompt = ("You are assisting a SOC analyst. Answer the question using ONLY the sources below, and cite each "
              "source you use by its name in square brackets, e.g. [Cluster 9]. When the question asks which "
              "groups have some property, go through every entry in MATCHING GROUPS. If the sources do not "
              f"contain the answer, say so.\n\n{chr(10).join(parts)}\n\nQUESTION: {question}")
    body = {"model": RAG_MODEL, "stream": False, "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": 42, "num_ctx": 6144, "num_predict": 700}}
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())["message"]["content"]


def main():
    if len(sys.argv) < 2:
        raise SystemExit('usage: python part_e_ask.py "your question"')
    question = " ".join(sys.argv[1:])
    words, matched, detailed = retrieve(question)
    print(f"keywords: {words or 'none'}")
    if matched:
        # Printed straight from the index: a model summarising a long list drops entries.
        print(f"\nGroups whose alerts mention {', '.join(words)} ({len(matched)}, largest first):")
        for c in sorted(matched, key=lambda c: -c["alerts"]):
            print(f"  {c['group']:<22} {c['alerts']:>9,} alerts  {c['title'][:45]:<45}  ATT&CK: {c['techniques']}")
    print(f"\nmost similar sources: {', '.join(c['group'] for c in detailed)}\n")
    print(answer(question, matched, detailed))


if __name__ == "__main__":
    main()
