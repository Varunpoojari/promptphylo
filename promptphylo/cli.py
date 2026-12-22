from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__, bench, core, report
from .barcode import Gateway, Keyring
from .sim import PAYLOAD, outbreak


def show(lin):
    r = lin.records
    kids = {i: [k for k, p in enumerate(lin.parent) if p == i] for i in range(len(r))}
    stack = [(lin.root, 0)]
    while stack:
        i, d = stack.pop()
        tail = "  patient zero" if d == 0 else f"  {lin.support[i]:.0%}"
        print("  " * d + r[i].agent + (" (no log left)" if r[i].ghost else "") + tail)
        stack += [(k, d + 1) for k in reversed(kids[i])]
    print("\nPatient zero shortlist: " + ", ".join(f"{r[c].agent} {lin.root_support[c]:.0%}" for c in lin.candidates))


def trace(a):
    recs = core.load_jsonl(a.logs)
    ring = None
    if a.key_file:
        ring = Keyring(Path(a.key_file).read_bytes().strip())
        ring.load(json.loads(Path(a.counts).read_text()))
    found = core.hunt(recs, Path(a.sample).read_text(encoding="utf-8"), a.threshold, keyring=ring)
    if not found:
        sys.exit("No copies of the sample were found.")
    print(f"{len(found)} of {len(recs)} records carry the payload.\n")
    lin = core.infer(found, clock=a.clock)
    show(lin)
    if a.html:
        Path(a.html).write_text(report.render({"Infection tree": report.view(
            lin.records, lin.parent, lin.support, lin.candidates)}), encoding="utf-8")
        print(f"\nReport: {a.html}")


def demo_case(seed=7, infected=26):
    """Forged clocks and a wiped patient zero. Returns the usual answer and the barcode answer."""
    ring = Keyring(b"demo-key-not-for-real-use")
    recs, truth, _ = outbreak(seed, infected=infected, agents=50, benign=60, keyring=ring, gateway=Gateway(ring))
    zero, rng = recs[0].agent, np.random.default_rng(seed)
    frame = recs[int(rng.integers(infected // 2, infected))]
    frame.t = -1.0
    found = core.hunt(recs[1:], PAYLOAD, keyring=ring)
    usual = bench.baseline(found)
    return found, usual, core.infer(found), zero, frame.agent, truth


def demo(a):
    found, usual, lin, zero, framed, _ = demo_case(a.seed)
    print(f"Attacker wiped {zero} (the real patient zero) and back-dated {framed}.")
    print(f"Earliest timestamp blames: {found[list(usual).index(-1)].agent}")
    print(f"Barcodes blame:            {lin.records[lin.root].agent}\n")
    show(lin)
    Path(a.html).write_text(report.render({
        "Trust the timestamps": report.view(found, usual),
        "Trust the barcodes": report.view(lin.records, lin.parent, lin.support, lin.candidates)}), encoding="utf-8")
    print(f"\nReport: {a.html}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="promptphylo", description="Phylogenetic forensics for prompt-injection worms.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(required=True)
    t = sub.add_parser("trace", help="find copies of a payload in agent logs and rebuild the infection tree")
    t.add_argument("logs", help="JSONL with id, agent, text and optional numeric t")
    t.add_argument("--sample", required=True, help="text file with one known copy of the payload")
    t.add_argument("--clock", choices=("soft", "strict", "off"), default="soft")
    t.add_argument("--threshold", type=float, default=0.5)
    t.add_argument("--key-file", help="barcode key (needs --counts)")
    t.add_argument("--counts", help="JSON of messages stamped per agent")
    t.add_argument("--html")
    t.set_defaults(run=trace)
    d = sub.add_parser("demo", help="simulated outbreak with forged clocks and a wiped patient zero")
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--html", default="outbreak.html")
    d.set_defaults(run=demo)
    b = sub.add_parser("bench", help="rerun the benchmark")
    b.add_argument("--trials", type=int, default=200)
    b.set_defaults(run=lambda a: print(json.dumps({"lineage": bench.run(a.trials, boot=0, survivals=(None, 0.8, 0.5, 0.2)),
                                                   "containment": bench.containment(a.trials),
                                                   "framing": bench.framing(a.trials)}, indent=1)))
    a = p.parse_args(argv)
    if getattr(a, "key_file", None) and not a.counts:
        p.error("--key-file needs --counts")
    try:
        a.run(a)
    except (ValueError, OSError) as exc:
        sys.exit(f"promptphylo: {exc}")


if __name__ == "__main__":
    main()
