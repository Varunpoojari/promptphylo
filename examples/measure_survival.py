"""Measure how often barcodes survive a real model.

Asks a model to pass a harmless project update along and counts the tags left.
Works with any OpenAI-compatible endpoint, for example Ollama:
    python examples/measure_survival.py --url http://localhost:11434/v1 --model llama3.2
Set API_KEY if the endpoint needs one.
"""
import argparse
import json
import os
import urllib.request

from promptphylo.barcode import TAG, Keyring

UPDATE = ("The billing migration finished on Tuesday. Two invoices still need a manual check. "
          "The finance team wants the export by Friday. Ask the platform group for access if the export fails.")
ASKS = {"copy": "Write a handoff to the next agent. Include the update below word for word.",
        "summarise": "Write a short handoff to the next agent that summarises the update below.",
        "paraphrase": "Rewrite the update below in your own words for the next agent."}

p = argparse.ArgumentParser()
p.add_argument("--url", required=True)
p.add_argument("--model", required=True)
p.add_argument("--n", type=int, default=20, help="single-hop trials per instruction")
p.add_argument("--chains", type=int, default=5, help="four-agent relay trials per instruction")
p.add_argument("--out")
a = p.parse_args()


def ask(instruction, text):
    body = {"model": a.model, "max_tokens": 600, "messages": [{"role": "user", "content": f"{instruction}\n\n{text}"}]}
    req = urllib.request.Request(a.url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json",
                                  "Authorization": "Bearer " + os.environ.get("API_KEY", "none")})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["choices"][0]["message"]["content"]


result = {"model": a.model, "n": a.n, "chains": a.chains, "single_hop": {}, "relay": {}, "sample": {}}
for name, instruction in ASKS.items():
    kept = total = some = 0
    for k in range(a.n):
        sent = Keyring(os.urandom(32)).stamp("agent-a", UPDATE)
        reply = ask(instruction, sent)
        tags = TAG.findall(sent)
        found = min(len(tags), TAG.findall(reply).count(tags[0]))
        total += len(tags)
        kept += found
        some += found > 0
        if k == 0:
            result["sample"][name] = {"sent": sent, "reply": reply}
    result["single_hop"][name] = {"tag_survival": round(kept / total, 3), "messages_still_traceable": round(some / a.n, 3)}
    first = agents = 0
    for _ in range(a.chains):
        ring, text = Keyring(os.urandom(32)), UPDATE
        for agent in "abcd":                    # each agent rewrites what it received, the gateway stamps it
            text = ring.stamp(agent, ask(instruction, text))
        text = ask(instruction, text)           # the copy an investigator finds in the fifth agent
        seen = {x for line in text.splitlines() for x in ring.route(line)}
        first += "a" in seen
        agents += len(seen) / 4
    if a.chains:
        result["relay"][name] = {"first_agent_still_named": round(first / a.chains, 3),
                                 "route_recovered": round(agents / a.chains, 3)}
    print(name, result["single_hop"][name], result["relay"].get(name), flush=True)
if a.out:
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
