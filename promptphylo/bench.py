"""Benchmark on simulated outbreaks. Tuning used seeds 0-59; reported numbers use seeds from 1000."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import core
from .barcode import Gateway, Keyring
from .sim import LEVELS, PAYLOAD, outbreak

SCENARIOS = {"honest": "all clocks correct", "skewed": "every agent's clock is off by a random amount",
             "forged": "attacker post-dates patient zero and back-dates an innocent agent",
             "wiped": "30% of infected records deleted, patient zero's always", "no clock": "no timestamps at all"}


def damage(recs, truth, how, rng):
    span = max(r.t for r in recs)
    if how == "skewed":
        for r in recs:
            r.t += rng.normal(0, 0.15 * span)
    elif how == "forged":
        recs[0].t = 0.9 * span
        recs[rng.integers(len(recs) // 2, len(recs))].t = -1.0
    elif how == "wiped":
        gone = {r.id for r in recs[1:] if rng.random() < 0.3} | {"n0"}
        recs = [r for r in recs if r.id not in gone]
        def up(p):                                          # nearest surviving ancestor
            while p in gone and p != "n0":
                p = truth[p]
            return p
        truth = {r.id: up(truth[r.id]) for r in recs}
    elif how == "no clock":
        for r in recs:
            r.t = None
    recs = [recs[i] for i in rng.permutation(len(recs))]    # input order must not leak the answer
    return recs, truth


def baseline(recs):
    """Common practice: earliest stamp is patient zero, parent is the most similar earlier copy."""
    x = core._features([r.payload for r in recs])
    shared = x @ x.T
    size = x.sum(1)
    sim = shared / (size[:, None] + size[None, :] - shared)
    if recs[0].t is None:
        root = int(size.argmax())                           # no clock: guess the longest copy
        np.fill_diagonal(sim, -1)
        par = sim.argmax(0)
    else:
        t = np.array([r.t for r in recs])
        root = int(t.argmin())
        sim[t[:, None] >= t[None, :]] = -1
        par = sim.argmax(0)
    par[root] = -1
    return par


def score(recs, par, truth, zero):
    """Share of links right, and whether the root is the true patient zero.

    Truth links point to the nearest ancestor whose log survives, or to patient
    zero, so other barcode-only ghosts are skipped when following a prediction up.
    """
    def up(p):
        while p >= 0 and recs[p].ghost and recs[p].agent != zero:
            p = par[p]
        return p
    name = ["n0" if r.agent == zero else r.id for r in recs]
    right = [(q := up(p)) >= 0 and name[q] == truth[r.id]
             for r, p in zip(recs, par) if not r.ghost and truth[r.id]]
    return np.mean(right), recs[list(par).index(-1)].agent == zero


def trial(args):
    seed, level, how, survival, boot = args
    row = {}
    for name, ring in (("text", None), ("barcode", Keyring(b"benchmark-key-000"))):
        # survival None: models drop every tag and the gateway puts history back
        gate = Gateway(ring) if ring and survival is None else None
        recs, truth, _ = outbreak(seed, level=level, keyring=ring, survival=survival, gateway=gate)
        zero = recs[0].agent
        recs, truth = damage(recs, truth, how, np.random.default_rng(seed + 10**6))
        recs = core.hunt(recs, PAYLOAD, keyring=ring)
        lin = core.infer(recs, bootstrap=boot, seed=seed)
        r = lin.records
        row[name + "_edge"], row[name + "_root"] = score(r, lin.parent, truth, zero)
        if boot:
            row[name + "_covered"] = zero in [r[c].agent for c in lin.candidates]
            row[name + "_shortlist"] = len(lin.candidates)
        if ring is None:
            row["usual_edge"], row["usual_root"] = score(recs, [int(p) for p in baseline(recs)], truth, zero)
    return row


def run(trials=200, start=1000, boot=100, workers=None, levels=LEVELS, scenarios=SCENARIOS, survivals=(0.8,)):
    out = []
    with ProcessPoolExecutor(workers) as pool:
        for q in survivals:
            for level in levels:
                for how in scenarios:
                    rows = list(pool.map(trial, [(start + s, level, how, q, boot) for s in range(trials)], chunksize=5))
                    out.append({"mutation": level, "scenario": how, "survival": q, "trials": trials,
                                **{k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}})
    return out


def containment(trials=200, start=1000, agents=90, survival=0.8):
    """Agents infected when an outbreak runs to its end, by gateway hop limit."""
    out = []
    for limit in (None, 3, 2, 1):
        sizes = []
        for s in range(trials):
            recs, _, _ = outbreak(start + s, infected=agents, agents=agents, keyring=Keyring(b"benchmark-key-000"),
                                  survival=survival, max_hops=limit)
            sizes.append(len(recs))
        out.append({"max_hops": limit, "median_infected": float(np.median(sizes)), "p90": float(np.percentile(sizes, 90)),
                    "agents": agents, "survival": survival, "trials": trials})
    return out


def framing(trials=200, start=1000, survival=0.8):
    """Attacker plants a stolen genuine tag in the first payload. No timestamps are available."""
    from .barcode import strip
    from .sim import PAYLOAD as seed_text
    out = []
    for cleaned in (False, True):
        named = framed = 0
        for s in range(trials):
            ring = Keyring(b"benchmark-key-000")
            names = [r.agent for r in outbreak(start + s)[0]]
            victim = names[len(names) // 2]
            planted = ring.stamp(victim, seed_text)
            recs, _, _ = outbreak(start + s, keyring=ring, survival=survival,
                                  payload=strip(planted) if cleaned else planted)
            zero = recs[0].agent
            for r in recs:
                r.t = None
            lin = core.infer(core.hunt(recs, PAYLOAD, keyring=ring), bootstrap=0)
            blamed = lin.records[lin.root].agent
            named += blamed == zero
            framed += blamed == victim
        out.append({"tags_stripped_at_entry": cleaned, "patient_zero_named": named / trials,
                    "victim_framed": framed / trials, "trials": trials})
    return out
