"""Undo cheap disguises, so a payload cannot dodge matching by re-encoding itself."""
from __future__ import annotations

import base64
import binascii
import codecs
import re
import unicodedata

# Cyrillic and Greek letters that look Latin. Only used inside words that mix scripts.
LOOKALIKE = str.maketrans("аеорсухіјѕһԁԛԝАВЕКМНОРСТХІЈЅαοερτνικΑΒΕΖΗΙΚΜΝΟΡΤΥΧ",
                          "aeopcyxijshdqwABEKMHOPCTXIJSaoeptvikABEZHIKMNOPTYX")
BLOB = re.compile(r"[A-Za-z0-9+/_-]{24,}={0,2}")
MAX_BLOB = 20_000


def clean(text: str) -> str:
    """Fold compatibility forms, drop invisible characters and swap look-alike letters."""
    text = "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf")

    def fix(m):
        w = m[0]
        return w.translate(LOOKALIKE) if re.search(r"[A-Za-z]", w) and re.search(r"[Ͱ-ӿ]", w) else w
    return re.sub(r"\w+", fix, text)


def _readable(raw: bytes) -> str | None:
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    good = sum(c.isprintable() or c in "\n\t" for c in s)
    return s if len(s) >= 12 and good / len(s) > 0.97 and " " in s.strip() else None


def hidden(text: str) -> list[str]:
    """Plain texts found inside base64 or hex blobs."""
    out = []
    for m in BLOB.finditer(text):
        blob = m[0][:MAX_BLOB]
        tries = []
        if re.fullmatch(r"[0-9A-Fa-f]+", blob) and len(blob) % 2 == 0:
            tries.append(lambda: bytes.fromhex(blob))
        tries.append(lambda: base64.urlsafe_b64decode(blob.rstrip("=").replace("+", "-").replace("/", "_")
                                                      + "=" * (-len(blob.rstrip("=")) % 4)))
        for t in tries:
            try:
                s = _readable(t())
            except (binascii.Error, ValueError):
                continue
            if s:
                out.append(s)
                break
    return out


def mirrored(text: str) -> list[str]:
    """ROT13 and reversed readings, compared by words only."""
    return [codecs.encode(text, "rot13"), text[::-1]]
