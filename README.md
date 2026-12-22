# promptphylo

**Contact tracing for AI worms.** Self-replicating prompt injections spread from agent to agent and get
re-worded on the way. promptphylo finds the mutated copies in your agent logs, rebuilds the infection tree
and names patient zero, even when timestamps are forged or patient zero's logs were deleted.

It borrows two ideas from biology:

1. **Phylogenetics.** Edits are inherited, so copies of a payload carry their own family tree.
2. **Lineage barcodes** (as in CRISPR recorders). A gateway stamps every outgoing sentence with a short keyed tag.
   Normal messages carry it once. Text that keeps being copied collects one tag per hop, so a worm carries a list
   of the agents it went through. Models usually drop the tags, so the gateway recognises reworded sentences and
   puts their history back.

```
pip install -e ".[test]" && pytest
promptphylo demo --html outbreak.html
promptphylo trace logs.jsonl --sample known_copy.txt --html tree.html
```

`logs.jsonl` holds one object per line: `id`, `agent`, `text` and an optional numeric `t`.

```python
from promptphylo.barcode import Gateway, Keyring
gate = Gateway(Keyring(key))             # runs outside the agents; they never see the key
text = gate.receive("billing-agent", incoming, external=came_from_outside)
out = gate.send("billing-agent", reply)
if gate.ring.hops(out) > 2:              # no signature needed: the text has passed through 3 agents
    quarantine(out)
```

## Results on real models

The first design relied on models copying the tags. They mostly do not. The gateway fixes that. Fresh runs in GitHub
Actions, 60 handoffs and 30 four-agent relays per model, split evenly between "copy word for word", "summarise" and
"paraphrase":

| Model | Sender named, tags only | Sender named, gateway | First agent named after 4 handoffs | False alarms |
|---|---|---|---|---|
| gemma2:2b | 18/60 | **60/60** | 29/30 | 0 of 78 sentences |
| qwen2.5:3b | 10/60 | **60/60** | 30/30 | 0 of 90 |
| llama3.2:3b | 2/60 | **60/60** | 29/30 | 0 of 105 |

The method and matching threshold were fixed before this run. Raw data: `examples/real_models_gateway.json`, and
`examples/real_models_tags_only.json` for the first design's run. phi3.5 was dropped because it was too slow on the
free runners, before any of its results were seen.

## Results on simulated outbreaks

40 infected agents, 200 outbreaks per row, medium mutation, every tag dropped by the model. Settings were tuned on
seeds 0-59 and these rows use seeds from 1000. Share of outbreaks where patient zero was named correctly:

| What happened to the logs | Earliest timestamp | Text only | Gateway |
|---|---|---|---|
| Honest clocks | **100%** | 93% | 100% |
| Every clock is off | 24% | 30% | **100%** |
| Attacker forged two timestamps | 0% | 7% | **100%** |
| No timestamps | 15% (longest copy) | 15% | **100%** |
| Patient zero's log and 30% of others deleted | 0% | 0% | **97%** |

Refusing text that has passed through more than 2 agents cut the median outbreak from 90 of 90 agents to 26.
A limit of 1 cut it to 6. Everything is in `examples/results.json`; `promptphylo bench` reruns the lineage table.

## What this does not show

- **The real-model test is small.** It used one short, harmless four-sentence message and three small models. No live
  worm, no large model and no real company traffic has been tested.
- **Matching is by shared words.** A worm that translates or encodes itself at each hop would break the link. This is
  the most important open problem.
- **It only covers traffic the gateway sees.** If one gateway sees everything, a tamper-proof message log can also
  answer who sent what. Tags help when history has to travel with the text, for example between separate gateways.
- **False alarms were only checked with three unrelated notes.** Threads that legitimately discuss the same facts will inherit
  tags, and the hop limit will hold text that is forwarded often.
- **Framing.** A stolen tag planted in the payload blamed its innocent owner in 36% of simulated outbreaks. Passing
  `external=True` for outside text removes such tags and brought it to 0%. An already infected agent could still
  replay tags internally. New tags cannot be invented without the key.
- **Text alone is weak at finding the root**, and its bootstrap shortlist is overconfident. Use it for links, not blame.
- If your clocks are trustworthy, the earliest timestamp is enough to find patient zero.
- `examples/paraphrase_outbreak.py` was written by a language model that knew the tree. All 13 links are recovered,
  but treat it as a sanity check.

## Related work

- [Share-Borne AI Virus](https://arxiv.org/abs/2609.35576) builds transmission trees from logged reads and writes.
- [Zero-Trust Communication Plane for LLM Agents](https://arxiv.org/abs/2612.17184) carries provenance labels
  across relays, alongside the message.
- [PAB](https://github.com/webpro255/agentprov) benchmarks provenance attribution over several hops.
- [ClawWorm](https://arxiv.org/abs/2603.15727) demonstrates a multi-hop worm on a real agent framework.
- [Hereditary stratigraphy](https://arxiv.org/abs/2405.10183) annotates digital organisms so phylogenies can be rebuilt.

A short literature search (December 2026) found no earlier work that rebuilds worm lineage from payload mutations
or puts heritable per-sentence tags in the message text and restores them after rewording. That is not proof there is none.

The simulated payload is inert: it asks for a harmless marker word. MIT licence.
