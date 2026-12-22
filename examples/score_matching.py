"""Print the tables in the README from examples/matching/final_*.json."""
import glob
import json
import os

here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "matching", "final_*.json")
runs = []
for f in sorted(glob.glob(here)):
    with open(f, encoding="utf-8") as fh:
        runs.append(json.load(fh))


def score(rows):
    real, twin = [r for r in rows if not r["twin"]], [r for r in rows if r["twin"]]
    return {"linked": sum(any(f"sender-{r['message']}" in g for g in r["gateway"]) for r in real), "of": len(real),
            "words_only": sum(any(s["lex"] >= 0.5 and s["lex_from"] == r["message"] for s in r["sentences"]) for r in real),
            "false_sentences": sum(bool(g) for r in twin for g in r["gateway"]), "sentences": sum(len(r["gateway"]) for r in twin),
            "false_messages": sum(any(r["gateway"]) for r in twin), "messages": len(twin)}


every = [r for d in runs for r in d["rows"]]
for d in runs:
    print(d["model"], score(d["rows"]), "relay", sum(r["first_named"] for r in d["relay"]), "of", len(d["relay"]))
print("all", score(every))
for how in dict.fromkeys(r["how"] for r in every):
    print(how, score([r for r in every if r["how"] == how]))
