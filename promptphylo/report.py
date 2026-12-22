"""Self-contained HTML report. Log text is attacker-controlled, so it is only ever inserted as text."""
from __future__ import annotations

import difflib
import json
from pathlib import Path


def diff(old: str, new: str) -> list:
    a, b, out = old.split(), new.split(), []
    for op, i, j, k, m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(["=", " ".join(a[i:j])])
            continue
        if j > i:
            out.append(["-", " ".join(a[i:j])])
        if m > k:
            out.append(["+", " ".join(b[k:m])])
    return out


def view(records, parent, support=None, candidates=()):
    nodes = []
    for i, r in enumerate(records):
        p = parent[i]
        route = max(r.routes, key=len) if r.routes else []
        nodes.append({"agent": r.agent, "id": r.id, "t": r.t, "p": int(p), "ghost": r.ghost, "route": route,
                      "support": None if support is None else round(support[i], 3), "suspect": i in candidates,
                      "diff": [["=", r.payload]] if p < 0 or r.ghost else diff(records[p].payload, r.payload)})
    return nodes


def render(views: dict, title="Infection tree", extra="") -> str:
    """views maps a button label to the output of view()."""
    data = json.dumps(views, ensure_ascii=True).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    safe = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    page = (Path(__file__).parent / "report.html").read_text(encoding="utf-8")
    return page.replace("__TITLE__", safe).replace("<!--EXTRA-->", extra).replace("__DATA__", data)
