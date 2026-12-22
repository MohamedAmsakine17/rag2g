"""Structure-aware chunking.

- Chunks never straddle a heading: a section change flushes the current chunk.
- Each chunk carries a `context` line ("Doc title > Section > Sub-section") that is
  prepended when embedding / shown to the LLM, so short chunks stay self-describing
  (cheap, LLM-free version of "contextual retrieval").
- Tables are chunked by row groups and every group repeats the header, so a row
  split onto page 7 is still readable without page 6.
- A short line just before a table ("Anomalies du projet X (8)", "FICHE D'IDENTIFICATION
  BANCAIRE") is the table's caption: it goes into the context of every row group instead
  of becoming a one-line chunk of its own.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Iterator

from .parsing import Block, _COLUMN_YEAR, column_header

TARGET_CHARS = 1100     # ~280 tokens of French text
MAX_CHARS = 1600
MIN_CHARS = 200
CAPTION_CHARS = 150

_SENT = re.compile(r"(?<=[.!?;:\u061B\u061F])\s+(?=[A-ZÀ-ÖØ-Þ0-9«\"(\u0621-\u064A])")   # Arabic: ؛ ؟ and no capitals


@dataclass
class Chunk:
    ordinal: int
    context: str
    text: str
    kind: str              # text | table
    page_start: int | None
    page_end: int | None

    def embed_text(self) -> str:
        return f"{self.context}\n{self.text}" if self.context else self.text


def _sentences(text: str) -> list[str]:
    out = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        out.extend(s for s in _SENT.split(para) if s)
    return out


def _split_long(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    parts, cur = [], ""
    for s in _sentences(text):
        while len(s) > MAX_CHARS:          # pathological: no sentence breaks
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(s[:MAX_CHARS])
            s = s[MAX_CHARS:]
        if cur and len(cur) + len(s) + 1 > TARGET_CHARS:
            parts.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}" if cur else s
    if cur:
        parts.append(cur)
    return parts


def _row_parts(row: list[str]) -> Iterator[str]:
    """Keep continuation cells under their original columns, including empty cells."""
    line = " | ".join(row)
    if len(line) <= MAX_CHARS:
        yield line
        return
    # Avoid multiplying text size by repeating hundreds of empty columns.
    capacity = MAX_CHARS - 3 * (len(row) - 1)
    if capacity < MAX_CHARS // 2:
        for i in range(0, len(line), MAX_CHARS):
            yield line[i:i + MAX_CHARS]
        return
    cells = [""] * len(row)
    remaining = capacity
    for i, cell in enumerate(row):
        offset = 0
        while offset < len(cell):
            if not remaining or (offset == 0 and remaining < len(cell) <= capacity):
                yield " | ".join(cells)
                cells = [""] * len(row)
                remaining = capacity
            piece = cell[offset:offset + remaining]
            cells[i] = piece
            offset += len(piece)
            remaining -= len(piece)
    yield " | ".join(cells)


def chunk_blocks(blocks: Iterable[Block], title: str) -> Iterator[Chunk]:
    headings: list[tuple[int, str]] = []
    buf: list[str] = []
    buf_pages: list[int] = []
    ordinal = 0
    last_header: list[str] | None = None
    last_caption = ""

    def context(extra: str = "") -> str:
        return " > ".join([title] + [h for _, h in headings] + ([extra] if extra else []))

    def flush() -> Iterator[Chunk]:
        nonlocal ordinal, buf, buf_pages
        text = "\n".join(buf).strip()
        if text:
            pages = [p for p in buf_pages if p is not None]
            for piece in _split_long(text):
                yield Chunk(ordinal, context(), piece, "text",
                            min(pages) if pages else None, max(pages) if pages else None)
                ordinal += 1
        buf, buf_pages = [], []

    for b in blocks:
        if b.kind == "heading":
            yield from flush()
            last_header, last_caption = None, ""
            lvl = max(1, b.level or 1)
            headings = [(l, h) for l, h in headings if l < lvl]
            headings.append((lvl, b.text[:150]))
            continue

        if b.kind == "table":
            caption = ""
            if buf and len(buf[-1]) <= CAPTION_CHARS and "\n" not in buf[-1].strip() \
                    and not buf[-1].rstrip().endswith("."):
                caption = buf.pop().strip().rstrip(":").strip()
                buf_pages.pop()
            yield from flush()
            header = b.header
            if header is None and last_header is not None and b.rows and len(b.rows[0]) == len(last_header):
                header = last_header        # table continued on next page without repeated header
                caption = caption or last_caption
            table_rows = b.rows
            # Some exports put a sparse group label above the actual periods.
            # Keep the first line too, including any unit or currency.
            prefix = ""
            if len(table_rows) > 1 and column_header(table_rows[0]) and (
                    not header or sum(bool(c) for c in header) <= 1
                    or sum(bool(_COLUMN_YEAR.fullmatch(c)) for c in table_rows[0]) >= 2):
                prefix = " | ".join(header or [])
                header = table_rows[0]
                table_rows = table_rows[1:]
            last_header = header or last_header
            last_caption = caption
            head_line = " | ".join(header) if header else ""
            if prefix:
                head_line = prefix + "\n" + head_line
            group, size = [], len(head_line)
            for line in (part for row in table_rows for part in _row_parts(row)):
                if group and size + len(line) + 1 > TARGET_CHARS:
                    yield Chunk(ordinal, context(caption), "\n".join(([head_line] if head_line else []) + group),
                                "table", b.page, b.page)
                    ordinal += 1
                    group, size = [], len(head_line)
                group.append(line)
                size += len(line) + 1
            if group:
                yield Chunk(ordinal, context(caption), "\n".join(([head_line] if head_line else []) + group),
                            "table", b.page, b.page)
                ordinal += 1
            continue

        # text block
        text = b.text.strip()
        if not text:
            continue
        current = sum(len(x) + 1 for x in buf)
        if buf and current + len(text) > TARGET_CHARS and current >= MIN_CHARS:
            tail = _sentences(buf[-1])[-1:] if buf else []
            tail_page = buf_pages[-1]
            yield from flush()
            # one sentence of overlap keeps a thought that spans the cut retrievable
            if tail and len(tail[0]) < 300:
                buf.append(tail[0])
                buf_pages.append(tail_page)
        buf.append(text)
        buf_pages.append(b.page)
    yield from flush()
