# promptphylo

**Contact tracing for AI worms.** Self-replicating prompt injections spread from agent to agent and get
re-worded on the way. promptphylo finds the mutated copies in your agent logs, rebuilds the infection tree
and names patient zero, even when timestamps are forged or patient zero's logs were deleted.

It borrows two ideas from biology:

1. **Phylogenetics.** Edits are inherited, so copies of a payload carry their own family tree.
2. **Lineage barcodes** (as in CRISPR recorders). A gateway stamps every outgoing sentence with a short keyed
   tag. Normal messages carry it once. Text that keeps being copied collects one tag per hop, so a worm
   carries a list of the agents it went through.

```
pip install -e ".[test]" && pytest
promptphylo demo --html outbreak.html
promptphylo trace logs.jsonl --sample known_copy.txt --html tree.html
```

`logs.jsonl` holds one object per line: `id`, `agent`, `text` and an optional numeric `t`.

```python
from promptphylo.barcode import Keyring
ring = Keyring(key)                      # keep this at the gateway, never in an agent's context
out = ring.stamp("billing-agent", message)
if ring.hops(out) > 2:                   # no signature needed: the text has passed through 3 agents
    quarantine(out)
```

## Results

Simulated outbreaks, 40 infected agents, 200 outbreaks per row, medium mutation, each tag surviving each hop with
probability 0.8. Settings were tuned on seeds 0-59 and these rows use seeds from 1000. Share of outbreaks where
patient zero was named correctly:

| What happened to the logs | Earliest timestamp | Text only | Barcodes |
|---|---|---|---|
| Honest clocks | **100%** | 93% | 100% |
| Every clock is off | 24% | 30% | **100%** |
| Attacker forged two timestamps | 0% | 7% | **100%** |
| No timestamps | 15% (longest copy) | 15% | **100%** |
| Patient zero's log and 30% of others deleted | 0% | 0% | **80%** |

Refusing text that has passed through more than 2 agents cut the median outbreak from 90 of 90 agents to 28.
A limit of 1 cut it to 6. All 45 conditions are in `examples/results.json`; `promptphylo bench` reruns them.

## What this does not show

- **No live model was used.** Mutation comes from a simulator that mostly drops words. How often real models keep
  the tags is the open question, and it decides everything: at 50% survival, forged clocks drop barcode accuracy
  from 100% to 63%, and at 20% to 18%. `examples/measure_survival.py` measures it on any OpenAI-compatible model, and the
  `real-models` workflow runs it on four open models in GitHub Actions.
- **Text alone is weak at finding the root.** With bad clocks it is close to guessing, and its bootstrap shortlist
  is overconfident (a nominal 90% list held patient zero in 12% of forged-clock runs). Use it for links, not blame.
- If your clocks are trustworthy, the earliest timestamp is enough to find patient zero.
- **Framing.** An attacker who has seen a real tag can plant it in the payload to implicate its owner. This blamed the
  innocent agent in 36% of simulated outbreaks. Running `barcode.strip()` on everything that enters from outside
  the fleet brought it to 0%. An already infected agent could still replay tags internally.
- A worm can tell agents to strip the tags, which has the same effect as low survival. New tags cannot be invented
  without the key.
- The hop limit also holds legitimate text forwarded that many times. No false-positive rate has been measured.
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
or puts heritable per-sentence tags in the message text. That is not proof there is none.

The simulated payload is inert: it asks for a harmless marker word. MIT licence.
