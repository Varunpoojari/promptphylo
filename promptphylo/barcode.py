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

from .core import sentences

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
