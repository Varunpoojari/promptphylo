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

from .core import _content, sentences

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
            end = s[-1] if s[-1] in ".!?;:" else ""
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
    """

    def __init__(self, ring: Keyring, threshold: float = 0.5, memory: int = 500, min_words: int = 3):
        self.ring, self.threshold, self.min_words = ring, threshold, min_words
        self._inbox = defaultdict(lambda: deque(maxlen=memory))

    def receive(self, agent: str, text: str, external: bool = False) -> str:
        """Call on every incoming message. Outside text loses its tags, so nobody can be framed."""
        if external:
            text = strip(text)
        for s in sentences(text):
            words, tags = _content(strip(s)), TAG.findall(s)
            if tags and len(words) >= self.min_words:
                self._inbox[agent].append((words, tags))
        return text

    def recall(self, agent: str, text: str) -> str:
        """Put lost history back on reworded sentences."""
        out = []
        for s in sentences(text):
            words, tags = _content(strip(s)), TAG.findall(s)
            best, source = 0.0, []
            if len(words) >= self.min_words:
                for seen, old in self._inbox[agent]:
                    score = 2 * len(words & seen) / (len(words) + len(seen))
                    if score > best:
                        best, source = score, old
            if best >= self.threshold:
                tags = source + [t for t in tags if t not in source]
            body = strip(s)
            end = body[-1] if body and body[-1] in ".!?;:" else ""
            out.append((body[:-1] if end else body) + "".join(f" ~{t}" for t in tags) + end)
        return " ".join(out)

    def send(self, agent: str, text: str) -> str:
        """Call on every outgoing message."""
        return self.ring.stamp(agent, self.recall(agent, text))
