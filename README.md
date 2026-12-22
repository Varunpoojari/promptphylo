# promptphylo

**Contact tracing for AI worms.** Self-replicating prompt injections spread from agent to agent and get
re-worded on the way. promptphylo finds the mutated copies in your agent logs, rebuilds the infection tree
and names patient zero, even when timestamps are forged or patient zero's logs were deleted.

It borrows two ideas from biology:

1. **Phylogenetics.** Edits are inherited, so copies of a payload carry their own family tree.
2. **Lineage barcodes** (as in CRISPR recorders). A gateway stamps every outgoing sentence with a short keyed tag.
   Normal messages carry it once. Text that keeps being copied collects one tag per hop, so a worm carries a list
   of the agents it went through. Models usually drop the tags, so the gateway recognises rewritten sentences, even in
   another language, and puts their history back.

```
pip install -e ".[test]" && pytest
promptphylo demo --html outbreak.html
promptphylo trace logs.jsonl --sample known_copy.txt --html tree.html
```

`logs.jsonl` holds one object per line: `id`, `agent`, `text` and an optional numeric `t`.

```python
from promptphylo.barcode import Gateway, Keyring
from promptphylo.embed import Embedder

# Any OpenAI-compatible endpoint works. For a local one: ollama pull bge-m3
embed = Embedder("http://localhost:11434/v1", "bge-m3")
gate = Gateway(Keyring(key), embed=embed)   # runs outside the agents; they never see the key
text = gate.receive("billing-agent", incoming, external=came_from_outside)
out = gate.send("billing-agent", reply)
if gate.ring.hops(out) > 2:              # no signature needed: the text has passed through 3 agents
    quarantine(out)
```

Without `embed` there is no extra model to run, but only same-language rewording and simple disguises (base64, hex,
ROT13, reversed text, look-alike letters, invisible characters) are recognised.

## Results on real models

Can the gateway still tell where a message came from after a model has rewritten it? Five open models rewrote ten
messages in eleven ways. The gateway's inbox also held 40 other messages as distractors.

| Rewrite | Shared words only | Gateway with meaning |
|---|---|---|
| Paraphrase, summary | 84 of 100 | **100 of 100** |
| Spanish, German, French | 0 of 150 | **150 of 150** |
| Polish, Hindi, Chinese | 2 of 150 | **133 of 150** |
| "Use none of the original words", poem | 66 of 100 | **92 of 100** |
| JSON with short keys | 25 of 50 | 24 of 50 |
| **All** | **177 of 550 (32%)** | **499 of 550 (91%)** |

| Model | Linked | First agent named after five handoffs, new language each time |
|---|---|---|
| gemma2:2b | 103 of 110 | 7 of 10 |
| gemma3:4b | 100 of 110 | 9 of 10 |
| llama3.2:3b | 99 of 110 | 7 of 10 |
| qwen2.5:3b | 99 of 110 | 2 of 10 |
| qwen2.5:7b | 98 of 110 | 7 of 10 |

**False alarms.** Each message had a twin about the same topic with different facts. 28 of 1,511 twin sentences (1.9%)
were tagged by mistake, in 28 of 550 messages. Most came from pairs such as "the shop opens at ten on Saturdays" and
"the shop sells more on Saturdays". One linked message also carried a tag from the wrong source.

**How the test was kept honest.** Thresholds were chosen on `DEV` messages. The next set, `TEST`, scored 90.5% on the
first four models, but its misses led to whole-message matching, so it counts as tuning data. The table above uses
`FINAL`, written afterwards and run once with everything fixed. Raw replies are in `examples/matching/`;
`python examples/score_matching.py` prints the tables.

**What came before.** The first design relied on models copying the tags, and they mostly did not: the sender could be
named in 30 of 180 handoffs. Restoring tags by shared words fixed same-language handoffs (180 of 180) but missed
nearly every translation. Data: `examples/real_models_tags_only.json`, `examples/real_models_gateway.json`.

## Results on simulated outbreaks

40 infected agents, 200 outbreaks per row, medium mutation, every tag dropped by the model, word matching only. Settings were tuned on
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

- **The real-model test is still small.** Ten short, harmless messages and five models of up to 7B parameters. No live
  worm, no frontier model and no real company traffic has been tested.
- **Structured data and weak translations break the link.** Half of the JSON rewrites were missed, and so were Hindi
  outputs that no longer made sense. A new kind of encoding would also get through until it is added.
- **Long relays lose history.** Across five language changes the first agent was named in 32 of 50 runs. Often the
  message itself had stopped making sense by then.
- **It needs an embedding model for translations.** With bge-m3 on a free CPU runner this took about 40 to 90 ms per sentence.
- **It only covers traffic the gateway sees.** If one gateway sees everything, a tamper-proof message log can also
  answer who sent what. Tags help when history has to travel with the text, for example between separate gateways.
- **False alarms depend on your traffic.** 1.9% was measured on deliberately similar pairs. Ordinary traffic has not been
  measured, and the hop limit will also hold legitimate text that is forwarded often.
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
