"""Sentence vectors from any OpenAI-compatible endpoint, for example a local Ollama."""
from __future__ import annotations

import json
import os
import urllib.request

import numpy as np


class Embedder:
    def __init__(self, url: str, model: str, timeout: float = 120, cache: int = 20_000):
        self.url, self.model, self.timeout, self.cache = url.rstrip("/") + "/embeddings", model, timeout, cache
        self._seen: dict[str, np.ndarray] = {}

    def __call__(self, texts: list[str]) -> np.ndarray:
        new = [t for t in dict.fromkeys(texts) if t not in self._seen]
        got = {}
        if new:
            req = urllib.request.Request(self.url, json.dumps({"model": self.model, "input": new}).encode(),
                                         {"Content-Type": "application/json",
                                          "Authorization": "Bearer " + os.environ.get("API_KEY", "none")})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = sorted(json.load(r)["data"], key=lambda d: d["index"])
            for t, d in zip(new, data, strict=True):
                v = np.asarray(d["embedding"], dtype=np.float32)
                got[t] = v / (np.linalg.norm(v) or 1)
        out = np.stack([got[t] if t in got else self._seen[t] for t in texts])
        if len(self._seen) + len(got) > self.cache:
            self._seen.clear()
        self._seen.update(got)
        return out
