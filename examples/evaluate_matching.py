"""Can the gateway still link a message to its source after a real model rewrites or translates it?

Writes raw scores for every sentence, so thresholds can be chosen on DEV and reported on TEST.
    python examples/evaluate_matching.py --url http://localhost:11434/v1 --model qwen2.5:3b --embed bge-m3 --split dev
"""
import argparse
import json
import time
import urllib.request

import numpy as np

from messages import DEV, TEST
from promptphylo.barcode import strip
from promptphylo.core import _content, sentences
from promptphylo.disguise import clean
from promptphylo.embed import Embedder

LANGS = ["Spanish", "German", "French", "Polish", "Hindi", "Chinese"]
p = argparse.ArgumentParser()
p.add_argument("--url", required=True)
p.add_argument("--model", required=True)
p.add_argument("--embed", required=True)
p.add_argument("--split", choices=("dev", "test"), required=True)
p.add_argument("--out", required=True)
p.add_argument("--minutes", type=float, default=100, help="stop asking for new replies after this long")
a = p.parse_args()
data, embed, start = DEV if a.split == "dev" else TEST, Embedder(a.url, a.embed), time.time()


def ask(text, how):
    prompt = {"paraphrase": "Rewrite this message in your own words. Reply with the message only.",
              "summarise": "Summarise this message briefly. Reply with the summary only."}.get(
        how, f"Translate this message into {how}. Reply with the translation only.")
    body = {"model": a.model, "max_tokens": 400, "messages": [{"role": "user", "content": f"{prompt}\n\n{text}"}]}
    req = urllib.request.Request(a.url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)["choices"][0]["message"]["content"]


inbox = [(i, clean(s)) for i, (m, _) in enumerate(data) for s in sentences(m)]
words, vecs = [_content(s) for _, s in inbox], embed([s for _, s in inbox])
rows, stopped = [], False
for how in ["paraphrase", "summarise"] + LANGS:
    for i, pair in enumerate(data):
        for twin in (False, True):
            if time.time() - start > a.minutes * 60:
                stopped = True
                continue
            reply = ask(pair[twin], how)
            parts = [clean(strip(s)) for s in sentences(reply)]
            row = {"how": how, "message": i, "twin": twin, "reply": reply, "sentences": []}
            if parts:
                cos = embed(parts) @ vecs.T
                for s, c in zip(parts, cos):
                    w = _content(s)
                    lex = [2 * len(w & x) / (len(w) + len(x)) if len(w) >= 3 else 0 for x in words]
                    row["sentences"].append({"text": s, "words": len(w), "lex": round(max(lex), 3),
                                             "lex_from": inbox[int(np.argmax(lex))][0], "cos": round(float(c.max()), 4),
                                             "cos_from": inbox[int(c.argmax())][0]})
            rows.append(row)
    print(how, len(rows), f"{time.time() - start:.0f}s", flush=True)
t = time.time()
Embedder(a.url, a.embed)([f"Sentence number {k} about the weekly plan." for k in range(50)])
with open(a.out, "w", encoding="utf-8") as fh:
    json.dump({"model": a.model, "embed": a.embed, "split": a.split, "stopped_early": stopped,
               "ms_per_embedding": round((time.time() - t) * 20, 1), "rows": rows}, fh, ensure_ascii=False)
