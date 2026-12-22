"""Find mutated copies of a prompt-injection payload and rebuild who infected whom.

Idea: a payload that spreads through language models is re-worded on the way.
Changes are inherited, so the copies carry their own family tree. Copying loses
words more easily than it invents the same words again, which gives the tree a
direction, and therefore a root (patient zero), without trusting the clock.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np

GAIN = 1.0      # cost of a feature the child has and the parent lacks
LOSS = 0.6      # cost of a feature the child lost (cheaper: omission is easy)
CLOCK = 2.0     # soft penalty when the parent is stamped later than the child
CONTACT = 8.0   # penalty when no known channel links parent to child
TAG_GAIN = 12.0 # a barcode the child has but the parent could not have passed on
TAG_LOSS = 1.0  # a barcode dropped in copying
ROOT = 1e6      # forces exactly one root

STOP = set("a an and any are as at be been but by can do does for from has have if in into is it its "
           "not of on or our so that the their them then there these they this to was we were when "
           "which will with you your please all also each every".split())


@dataclass
class Record:
    id: str
    agent: str
    text: str
    t: float | None = None
    payload: str = ""
    score: float = 0.0
    routes: list = field(default_factory=list)   # barcode route of each matched sentence
    ghost: bool = False                          # known only from barcodes, no log survives


@dataclass
class Lineage:
    records: list[Record]
    parent: list[int]                 # index of parent, -1 for patient zero
    support: list[float]              # bootstrap support for each parent link
    root_support: dict[int, float]    # record index -> share of bootstrap trees rooted there
    candidates: list[int] = field(default_factory=list)

    @property
    def root(self) -> int:
        return self.parent.index(-1)


def load_jsonl(path) -> list[Record]:
    out, seen = [], set()
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                r = Record(str(d["id"]), str(d["agent"]), str(d["text"]),
                           None if d.get("t") is None else float(d["t"]))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{n}: need JSON with id, agent, text and optional numeric t ({exc})")
            if r.id in seen:
                raise ValueError(f"{path}:{n}: duplicate id {r.id!r}")
            seen.add(r.id)
            out.append(r)
    return out


# ---------------------------------------------------------------- text
def tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", text.lower())


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?;:])\s+|(?<=[。！？；।])\s*|\n+", text) if s.strip()]


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def _content(s: str) -> frozenset:
    return frozenset(_stem(w) for w in tokens(s) if w not in STOP)


# ---------------------------------------------------------------- hunt
def hunt(records: list[Record], ioc: str, threshold: float = 0.5, min_words: int = 3,
         keyring=None) -> list[Record]:
    """Snowball from one known sample to its mutated relatives.

    Each newly matched sentence becomes a probe, so a distant descendant can be
    reached through the intermediate copies even if it no longer resembles the IOC.
    """
    from .barcode import strip
    docs = [[(s, _content(strip(s))) for s in sentences(r.text)] for r in records]
    hit: dict[tuple[int, int], float] = {}
    known = {c for c in map(_content, sentences(strip(ioc))) if len(c) >= min_words}
    if not known:
        raise ValueError("the sample is too short to hunt with")
    frontier = set(known)
    while frontier:
        fresh = set()
        for i, doc in enumerate(docs):
            for j, (_, c) in enumerate(doc):
                if (i, j) in hit or len(c) < min_words:
                    continue
                s = max(2 * len(c & k) / (len(c) + len(k)) for k in frontier)
                if s >= threshold:
                    hit[i, j] = s
                    if c not in known:
                        fresh.add(c)
        known |= fresh
        frontier = fresh
    out = []
    for i, r in enumerate(records):
        idx = [j for j in range(len(docs[i])) if (i, j) in hit]
        if idx:
            r.payload = strip(" ".join(docs[i][j][0] for j in idx))
            r.routes = [q for j in idx if keyring for q in [keyring.route(docs[i][j][0])] if q]
            r.score = max(hit[i, j] for j in idx)
            out.append(r)
    return out


# ---------------------------------------------------------------- tree
def _features(texts: list[str]) -> np.ndarray:
    sets = []
    for t in texts:
        w = tokens(t)
        sets.append(set(w) | {f"{a} {b}" for a, b in zip(w, w[1:])})
    vocab = {f: k for k, f in enumerate(sorted(set().union(*sets)))}
    x = np.zeros((len(texts), len(vocab)))
    for i, s in enumerate(sets):
        x[i, [vocab[f] for f in s]] = 1
    return x


def arborescence(w: np.ndarray) -> np.ndarray:
    """Minimum spanning arborescence rooted at node 0 (Chu-Liu/Edmonds, dense)."""
    n = len(w)
    w = w.copy()
    np.fill_diagonal(w, np.inf)
    w[:, 0] = np.inf
    par = w.argmin(0)
    par[0] = 0
    state = np.zeros(n, int)
    state[0] = -1
    cyc = None
    for s in range(1, n):
        v = s
        while state[v] == 0:
            state[v] = s
            v = par[v]
        if state[v] == s:
            cyc = [v]
            u = par[v]
            while u != v:
                cyc.append(u)
                u = par[u]
            break
    if cyc is None:
        return par
    cyc = np.array(cyc)
    rest = np.setdiff1d(np.arange(n), cyc)       # keeps 0 first
    m = len(rest)
    small = np.full((m + 1, m + 1), np.inf)
    small[:m, :m] = w[np.ix_(rest, rest)]
    enter = w[np.ix_(rest, cyc)] - w[par[cyc], cyc]
    small[:m, m] = enter.min(1)
    leave = w[np.ix_(cyc, rest)]
    small[m, :m] = leave.min(0)
    sp = arborescence(small)
    out = par.copy()
    for k in range(1, m):
        out[rest[k]] = cyc[leave[:, k].argmin()] if sp[k] == m else rest[sp[k]]
    src = sp[m]
    out[cyc[enter[src].argmin()]] = rest[src]
    return out


def _context(recs, clock, contacts):
    n = len(recs)
    extra = np.zeros((n, n))
    if clock != "off" and any(r.t is not None for r in recs):
        t = np.array([np.nan if r.t is None else r.t for r in recs])
        order = np.where(np.isnan(t), np.nan, np.argsort(np.argsort(t)))
        d = order[None, :] - order[:, None]                 # child minus parent
        late = np.nan_to_num(d, nan=1.0) <= 0               # unknown time is neutral
        extra += np.where(late, np.inf if clock == "strict" else CLOCK, 0.0)
        extra += 1e-3 * np.abs(np.nan_to_num(d)) / n        # tie-break only
    if contacts is not None:
        ok = np.array([[(a.agent, b.agent) in contacts for b in recs] for a in recs])
        extra += np.where(ok, 0.0, CONTACT)
    return extra


def _ghosts(recs):
    """Agents named by barcodes whose own copy is missing."""
    have, out = {r.agent for r in recs}, {}
    for r in recs:
        for q in r.routes:
            for k, a in enumerate(q):
                if a in have:
                    continue
                g = out.setdefault(a, (Record(f"ghost:{a}", a, "", None, r.payload, ghost=True), []))[0]
                if k == len(q) - 1:
                    g.payload = r.payload               # closest guess: text of a direct child
                if k and q[:k] not in g.routes:
                    g.routes.append(q[:k])
    return [g for g, _ in out.values()]


def _barcodes(recs):
    names = sorted({r.agent for r in recs})
    pos = {a: k for k, a in enumerate(names)}
    has = np.zeros((len(recs), len(names)))
    for i, r in enumerate(recs):
        for q in r.routes:
            has[i, [pos[a] for a in q if a != r.agent]] = 1
    own = np.eye(len(names))[[pos[r.agent] for r in recs]]
    passed = np.maximum(has, own)                           # what a parent can hand down
    both = passed @ has.T
    gain = has.sum(1)[None, :] - both
    loss = passed.sum(1)[:, None] - both
    backwards = has @ own.T                                 # parent already carries the child's tag
    return TAG_GAIN * (gain + 2 * backwards) + TAG_LOSS * loss


def _solve(x, weight, extra):
    xw = x * weight
    shared = xw @ x.T
    size = xw.sum(1)
    cost = GAIN * (size[None, :] - shared) + LOSS * (size[:, None] - shared) + extra
    n = len(x)
    w = np.full((n + 1, n + 1), np.inf)
    w[0, 1:] = ROOT
    w[1:, 1:] = cost
    return arborescence(w)[1:] - 1


def infer(records, clock="soft", contacts=None, bootstrap=200, seed=0, coverage=0.9) -> Lineage:
    """Rebuild the infection tree. clock: 'soft' (default), 'strict' or 'off'."""
    if clock not in ("soft", "strict", "off"):
        raise ValueError("clock must be soft, strict or off")
    if not records:
        raise ValueError("no infected records to build a tree from")
    if contacts is not None:
        contacts = {tuple(c) for c in contacts}
    records = list(records)
    tagged = any(r.routes for r in records)
    if tagged:
        records += _ghosts(records)
    x = _features([r.payload or r.text for r in records])
    extra = _context(records, clock, contacts)
    if tagged:
        extra += _barcodes(records)
    n, f = x.shape
    parent = _solve(x, np.ones(f), extra)
    rng = np.random.default_rng(seed)
    votes = np.zeros((n, n + 1))
    for _ in range(bootstrap):
        weight = rng.multinomial(f, np.full(f, 1 / f)).astype(float)
        jitter = rng.random((n, n)) * 1e-2                  # split exact ties fairly
        p = _solve(x, weight, extra + jitter)
        votes[np.arange(n), p] += 1                         # p == -1 lands in last column
    b = max(bootstrap, 1)
    roots = votes[:, n] / b
    support = [float(votes[i, parent[i]] / b) for i in range(n)]
    order = np.argsort(-roots, kind="stable")
    cand, acc = [], 0.0
    for i in order:
        if roots[i] == 0 or acc >= coverage - 1e-9:
            break
        cand.append(int(i))
        acc += roots[i]
    return Lineage(records, [int(p) for p in parent], support,
                   {int(i): float(roots[i]) for i in order if roots[i] > 0}, cand)
