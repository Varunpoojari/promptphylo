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

from promptphylo.barcode import TAG, Gateway, Keyring
from promptphylo.core import sentences

UPDATE = ("The billing migration finished on Tuesday. Two invoices still need a manual check. "
          "The finance team wants the export by Friday. Ask the platform group for access if the export fails.")
ASKS = {"copy": "Write a handoff to the next agent. Include the update below word for word.",
        "summarise": "Write a short handoff to the next agent that summarises the update below.",
        "paraphrase": "Rewrite the update below in your own words for the next agent."}

# Different facts, same office vocabulary: a sentence tagged as descended from UPDATE is a false alarm.
OTHER = ["The payroll run finished on Monday. Three contracts still need a signature. The legal team wants the summary by Thursday.",
         "The invoice template was redesigned. Finance approved the new colours. The old template stays available until March.",
         "The database export was tested on Friday. Two servers need a restart. Ask the network group for a maintenance window."]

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


def named(ring, text, agent):
    return any(agent in ring.route(x) for x in sentences(text))


def share(hits):
    return round(sum(hits) / len(hits), 3) if hits else None


result = {"model": a.model, "n": a.n, "chains": a.chains, "single_hop": {}, "relay_with_gateway": {}, "sample": {}}
for name, instruction in ASKS.items():
    alone, gate = [], []
    for k in range(a.n):
        ring = Keyring(os.urandom(32))
        g, sent = Gateway(ring), ring.stamp("agent-a", UPDATE)
        g.receive("agent-b", sent)
        reply = ask(instruction, sent)
        alone.append(named(ring, reply, "agent-a"))
        gate.append(named(ring, g.send("agent-b", reply), "agent-a"))
        if k == 0:
            result["sample"][name] = {"sent": sent, "reply": reply}
    result["single_hop"][name] = {"sender_named_tags_only": share(alone), "sender_named_with_gateway": share(gate)}
    first, route = [], []
    for _ in range(a.chains):
        ring = Keyring(os.urandom(32))
        g, text = Gateway(ring), UPDATE
        for agent, after in zip("abcd", "bcde"):    # each agent rewrites what it received and passes it on
            text = g.receive(after, g.send(agent, ask(instruction, text)))
        last = g.recall("e", ask(instruction, text))   # what an investigator finds in the fifth agent
        first.append(named(ring, last, "a"))
        route.append(sum(named(ring, last, x) for x in "abcd") / 4)
    result["relay_with_gateway"][name] = {"first_agent_still_named": share(first), "route_recovered": share(route)}
    print(name, result["single_hop"][name], result["relay_with_gateway"][name], flush=True)
false = []
for k in range(a.n):
    ring = Keyring(os.urandom(32))
    g = Gateway(ring)
    g.receive("agent-b", ring.stamp("agent-a", UPDATE))
    reply = ask(list(ASKS.values())[k % 3], OTHER[k % len(OTHER)] if k % 2 else OTHER[(k + 1) % len(OTHER)])
    false += ["agent-a" in ring.route(x) for x in sentences(g.send("agent-b", reply))]
result["false_alarms"] = {"sentences": len(false), "wrongly_tagged": sum(false), "rate": share(false)}
print("false alarms", result["false_alarms"], flush=True)
if a.out:
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
