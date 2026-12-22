"""Whole-message similarity for replies saved by evaluate_matching.py (tuning data only)."""
import argparse
import json

from messages import DEV, TEST
from promptphylo.barcode import strip
from promptphylo.disguise import clean
from promptphylo.embed import Embedder

p = argparse.ArgumentParser()
p.add_argument("--url", required=True)
p.add_argument("--embed", required=True)
p.add_argument("--out", required=True)
p.add_argument("files", nargs="+")
a = p.parse_args()
embed, out = Embedder(a.url, a.embed), []
for f in a.files:
    with open(f, encoding="utf-8") as fh:
        d = json.load(fh)
    data = DEV if d["split"] == "dev" else TEST
    box = [(i, m) for i, (m, _) in enumerate(data)]
    if d["split"] == "test":
        box += [(-1, m) for pair in DEV for m in pair]
    vecs = embed([clean(m) for _, m in box])
    for r in d["rows"]:
        body = clean(strip(r["reply"])).strip()
        c = embed([body])[0] @ vecs.T if body else [0] * len(box)
        k = max(range(len(box)), key=lambda j: c[j])
        out.append([f, r["how"], r["message"], r["twin"], round(float(c[k]), 4), box[k][0]])
with open(a.out, "w") as fh:
    json.dump(out, fh)
