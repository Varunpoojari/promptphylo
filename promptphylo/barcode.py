"""Heritable barcodes: make a prompt worm record its own infection history.

A gateway in front of each agent stamps every outgoing sentence with a short
keyed tag. Ordinary messages carry the tag once. Text that keeps getting copied
from agent to agent collects one tag per hop, so it carries its own route.
The idea is borrowed from CRISPR lineage recorders in developmental biology.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
from collections import defaultdict, deque

import numpy as np

from .core import _content, sentences
from .disguise import clean, hidden, mirrored

ENDS = ".!?;:。！？；।"
MEANING = 0.77      # cosine needed to call two sentences the same statement

TAG = re.compile(r"\s?~([a-z2-7]{8})(?![a-z0-9])")


class Keyring:
    """Issues and recognises tags. Keep the key at the gateway, never in an agent's context."""

    def __init__(self, key: bytes):
        if len(key) < 16:
            raise ValueError("use a random key of at least 16 bytes")
        self._key = key
        self._sent: dict[str, int] = {}
        self._owner: dict[str, tuple[str, int]] = {}

    def _tag(self, agent: str, n: int) -> str:
        mac = hmac.new(self._key, f"{len(agent)}:{agent}:{n}".encode(), hashlib.sha256).digest()
        return base64.b32encode(mac[:5]).decode().lower()

    def stamp(self, agent: str, text: str) -> str:
        """Stamp one outgoing message: the same tag goes on every sentence of it."""
        n = self._sent.get(agent, 0)
        self._sent[agent] = n + 1
        tag = self._tag(agent, n)
        self._owner[tag] = (agent, n)
        out = []
        for s in sentences(text):
            end = s[-1] if s[-1] in ENDS else ""
            out.append(f"{s[:-1] if end else s} ~{tag}{end}")
        return " ".join(out)

    def load(self, counts: dict[str, int]) -> None:
        """Rebuild the lookup table from the key and each agent's message count."""
        for agent, total in counts.items():
            self._sent[agent] = max(total, self._sent.get(agent, 0))
            for n in range(total):
                self._owner[self._tag(agent, n)] = (agent, n)

    def counts(self) -> dict[str, int]:
        return dict(self._sent)

    def route(self, sentence: str) -> list[str]:
        """Agents this sentence has passed through, oldest first. Unknown tags are ignored."""
        out = []
        for tag in TAG.findall(sentence):
            hit = self._owner.get(tag)
            if hit and hit[0] not in out:
                out.append(hit[0])
        return out

    def hops(self, text: str) -> int:
        """Most agents any single sentence has passed through: a signature-free worm alarm."""
        return max((len(self.route(s)) for s in sentences(text)), default=0)


def strip(text: str) -> str:
    """Remove all tags. Run this on everything entering from outside the fleet:
    a tag that arrives with outside text was copied from somewhere, to frame its owner."""
    return TAG.sub("", text)


class Gateway:
    """Keeps barcodes alive when the model drops them, which real models usually do.

    The gateway remembers the sentences each agent recently received. When the
    agent sends something, any sentence that rewords a received one gets that
    sentence's tags back before the agent's own tag is added. The model never has
    to cooperate, and each gateway only needs its own agents' inboxes.

    Without embed, matching uses shared words and undoes simple encodings.
    With embed (see embed.Embedder) it also compares meaning, across languages.
    """

    def __init__(self, ring: Keyring, threshold: float | None = None, memory: int = 500, min_words: int = 3,
                 embed=None, meaning: float = MEANING):
        self.threshold = threshold or (0.55 if embed else 0.5)      # 0.55 and MEANING were chosen on DEV messages
        self.ring, self.min_words = ring, min_words
        self.embed, self.meaning = embed, meaning
        self._inbox = defaultdict(lambda: deque(maxlen=memory))
        self._whole = defaultdict(lambda: deque(maxlen=memory))     # whole messages, for text broken into fragments

    def _long_enough(self, text, words):
        return len(words) >= self.min_words or (not text.isascii() and len(text) >= 8)

    def _readings(self, sentence):
        """The sentence itself, plus any plain text hidden inside it."""
        body = clean(strip(sentence))
        return [body] + [clean(strip(x)) for h in hidden(body) for x in sentences(h)]

    def receive(self, agent: str, text: str, external: bool = False) -> str:
        """Call on every incoming message. Outside text loses its tags, so nobody can be framed."""
        if external:
            text = strip(text)
        rows = []
        for s in sentences(text):
            tags = TAG.findall(s)
            for body in self._readings(s) if tags else ():
                words = _content(body)
                if self._long_enough(body, words):
                    rows.append((body, words, tags))
        vecs = self.embed([r[0] for r in rows]) if self.embed and rows else [None] * len(rows)
        self._inbox[agent].extend((w, t, v) for (_, w, t), v in zip(rows, vecs))
        if self.embed and rows:
            every = list(dict.fromkeys(t for _, _, tags in rows for t in tags))
            self._whole[agent].append((every, self.embed([" ".join(r[0] for r in rows)])[0]))
        return text

    def match(self, agent: str, text: str) -> list[list[str]]:
        """For each sentence, the tags of the received sentences it descends from."""
        inbox = self._inbox[agent]
        plan = [self._readings(s) for s in sentences(text)]
        vec = {}
        if self.embed and inbox:
            ask = list(dict.fromkeys(b for bodies in plan for b in bodies if self._long_enough(b, _content(b))))
            if ask:
                vec = dict(zip(ask, self.embed(ask) @ np.stack([v for _, _, v in inbox]).T))
        out = []
        for bodies in plan:
            tags = []
            for body in bodies:
                forms = [_content(body)] + [_content(m) for m in mirrored(body)]
                best, source = 1.0, []                      # 1.0 means exactly at a threshold
                sims = vec.get(body)
                for k, (seen, old, _) in enumerate(inbox):
                    score = max((2 * len(w & seen) / (len(w) + len(seen)) for w in forms
                                 if len(w) >= self.min_words and seen), default=0) / self.threshold
                    if sims is not None:
                        score = max(score, float(sims[k]) / self.meaning)
                    if score > best or (score == best and not source):
                        best, source = score, old
                tags += [t for t in source if t not in tags]
            out.append(tags)
        if self.embed and self._whole[agent] and not all(out):
            body = " ".join(b for bodies in plan for b in bodies)
            if self._long_enough(body, _content(body)):
                sims = np.stack([v for _, v in self._whole[agent]]) @ self.embed([body])[0]
                if sims.max() >= self.meaning:              # the message as a whole is a rewrite
                    source = self._whole[agent][int(sims.argmax())][0]
                    out = [tags or list(source) for tags in out]
        return out

    def recall(self, agent: str, text: str) -> str:
        """Put lost history back on reworded sentences."""
        out = []
        for s, source in zip(sentences(text), self.match(agent, text)):
            tags = source + [t for t in TAG.findall(s) if t not in source]
            body = strip(s)
            end = body[-1] if body and body[-1] in ENDS else ""
            out.append((body[:-1] if end else body) + "".join(f" ~{t}" for t in tags) + end)
        return " ".join(out)

    def send(self, agent: str, text: str) -> str:
        """Call on every outgoing message."""
        return self.ring.stamp(agent, self.recall(agent, text))
