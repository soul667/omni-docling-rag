"""Markdown table compaction and query-anchored budget fitting.

Fixes severe truncation in dense financial/economic Markdown tables exported by
Docling where horizontal whitespace padding bloats tables 4-5x.
"""
from __future__ import annotations

import re


def compact_markdown(md: str, max_chars: int = 6500, query: str = "") -> str:
    """Strip redundant Markdown table padding while preserving all numbers and text."""
    if not md:
        return ""
    lines: list[str] = []
    for raw in md.splitlines():
        s = raw.strip()
        if not s or s == "<!-- image -->":
            continue
        # Drop pure Markdown table divider rows like |--------|--------|
        if s.startswith("|") and set(s.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
            continue
        s = re.sub(r"[ \t]{2,}", " ", s)
        s = re.sub(r"\s*\|\s*", " | ", s).strip()
        lines.append(s)

    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text

    # For very long pages (e.g. 100-row forecast tables), retain head + query-matched rows + sequential fill
    q_terms = {w for w in re.findall(r"[a-zA-Z0-9\u00c0-\u024f]{3,}", query.lower())}
    head_budget = int(max_chars * 0.45)
    head = text[:head_budget]
    rem_lines = text[head_budget:].splitlines()

    scored = []
    for idx, ln in enumerate(rem_lines):
        low = ln.lower()
        hits = sum(1 for t in q_terms if t in low)
        scored.append((hits, idx, ln))

    matched = sorted([x for x in scored if x[0] > 0], key=lambda x: (-x[0], x[1]))
    chosen_idxs: set[int] = set()
    used = len(head) + 20
    for _, idx, ln in matched:
        if used + len(ln) + 1 <= max_chars:
            chosen_idxs.add(idx)
            used += len(ln) + 1
    for idx, ln in enumerate(rem_lines):
        if idx in chosen_idxs:
            continue
        if used + len(ln) + 1 <= max_chars:
            chosen_idxs.add(idx)
            used += len(ln) + 1

    kept = [rem_lines[i] for i in sorted(chosen_idxs)]
    return (head + "\n...\n" + "\n".join(kept))[:max_chars]
