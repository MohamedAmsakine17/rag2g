"""Extractive context for small prompts. No generated or rewritten passage text."""
import re

from .text import fold, is_stop, stem, tokens
from .verification import _field, _normalize, _values

_BOUNDARY = re.compile(r"\n+|(?<=[.!?؟。])\s+")


def _terms(text):
    return {stem(w) for w in tokens(fold(text)) if len(w) < 64 and not is_stop(w)}


def excerpts(query, chunks, budget, check_budget, anchors):
    """Pick a contiguous run of original lines per result and retain its offsets."""
    q = query[:1024]
    terms = _terms(q)
    field = _field(q, _normalize(q))
    blocks = []
    remaining = budget
    for rank, chunk in enumerate(chunks, 1):
        check_budget()
        text = chunk["text"]
        head = f"[{rank}] {chunk['doc_name']}" + (f" — {chunk['pages']}" if chunk['pages'] else "")
        section = chunk["section"].split(" > ")[-1]
        if section and section not in head and len(section) <= 80:
            head += " — " + section
        head += "\n"
        if remaining <= 2:
            break
        # A geometric split reserves half of the unspent budget for lower ranks.
        remaining -= 2 if rank > 1 else 0
        target = int(remaining / (2 - 0.5 ** (len(chunks)-rank)))
        allowance = target - len(head)
        anchor = anchors.get(rank, "")
        offset = text.find(anchor)
        start, end = 0, len(text)
        if end > allowance:
            lines = [0] + [m.end() for m in _BOUNDARY.finditer(text[:4096])]
            if lines[-1] < len(text):
                lines.append(len(text))
            best = -1
            weights = []
            for a, b in zip(lines, lines[1:]):
                line = text[a:b]
                if b-a > allowance:
                    weights.append(0)
                    continue
                words = _terms(line)
                matched = terms & words
                value = bool(field and _values(field, line))
                weights.append(3 * len(matched) + 4 * value + int(any(c.isdigit() for c in line))
                               + 3 * (offset <= a < offset + len(anchor)))
            left = total = 0
            for i, weight in enumerate(weights):
                total += weight
                while left <= i and lines[i+1] - lines[left] > allowance:
                    total -= weights[left]
                    left += 1
                if left <= i:
                    size = lines[i+1] - lines[left]
                    strength = total + size / (1 + allowance)
                    if strength > best:
                        best, start, end = strength, lines[left], lines[i+1]
            if best < 0:
                if len(head) + len(text) > remaining:
                    blocks.append("")
                    continue
        block = head + text[start:end]
        chunk["context_span"] = [start, end]
        blocks.append(block)
        remaining -= len(block)
    return blocks
