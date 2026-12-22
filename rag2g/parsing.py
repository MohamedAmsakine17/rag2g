"""Streaming file parsers.

Every parser is a generator of `Block`s so a 500-page PDF never sits in memory
at once: we hold one page (or one sheet row batch) at a time.
"""
from __future__ import annotations

import html
import io
import json
import os
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import BinaryIO, Iterator

MAX_ZIP_MEMBER_BYTES = 64 * 1024 * 1024  # skip absurd archive members
os.environ.setdefault("PYMUPDF_SUGGEST_LAYOUT_ANALYZER", "0")


@dataclass
class Block:
    kind: str                 # heading | text | table
    text: str
    page: int | None = None
    level: int = 0            # heading level (1 = top)
    header: list[str] | None = None   # table header (kind == table)
    rows: list[list[str]] = field(default_factory=list)  # table rows (kind == table)


@dataclass
class ParseReport:
    pages: int = 0
    pages_without_text: int = 0   # scanned pages left without text (no OCR available): OCR upstream
    pages_ocr: int = 0            # scanned pages read with the built-in OCR (rag2g.ocr)
    allow_ocr: bool = True        # False: leave scans to the caller's OCR (olmOCR first)
    skipped: list[str] = field(default_factory=list)
    max_archive_bytes: int = 256 * 2**20
    max_archive_members: int = 1000


IMAGES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
SUPPORTED = {".pdf", ".docx", ".xlsx", ".xlsm", ".pptx", ".txt", ".md", ".markdown",
             ".csv", ".tsv", ".json", ".jsonl", ".html", ".htm", ".zip"} | IMAGES


def parse(name: str, data: BinaryIO | bytes | Path, report: ParseReport | None = None) -> Iterator[Block]:
    """Dispatch on extension. `data` may be a path, raw bytes or a binary file object."""
    report = report if report is not None else ParseReport()
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        yield from _pdf(data, report)
    elif ext == ".docx":
        yield from _docx(data)
    elif ext in (".xlsx", ".xlsm"):
        yield from _xlsx(data)
    elif ext == ".pptx":
        yield from _pptx(data)
    elif ext in (".md", ".markdown", ".txt"):
        yield from _markdown(_read_text(data), report)
    elif ext in (".csv", ".tsv"):
        yield from _csv(_read_text(data), "\t" if ext == ".tsv" else None)
    elif ext == ".json":
        yield from _json(_read_text(data), report)
    elif ext == ".jsonl":                       # olmOCR writes one JSON record per line
        for line in _read_text(data).splitlines():
            if line.strip():
                yield from _json(line, report)
    elif ext in (".html", ".htm"):
        yield from _markdown(_html_to_text(_read_text(data)), report)
    elif ext == ".zip":
        yield from _zip(data, report)
    elif ext in IMAGES:
        yield from _image(data, ext, report)
    else:
        report.skipped.append(name)


# ---------------------------------------------------------------- helpers

def _read_bytes(data) -> bytes:
    if isinstance(data, bytes):
        return data
    if isinstance(data, Path):
        return data.read_bytes()
    return data.read()


def _read_text(data) -> str:
    raw = _read_bytes(data)
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _open_binary(data):
    if isinstance(data, Path):
        return str(data)
    if isinstance(data, bytes):
        return io.BytesIO(data)
    return data


_WS = re.compile(r"[ \t\u00a0\u202f]+")
_SOFT_IN_LINE = re.compile(r"\u00ad(?=[ \t]*[^\s\u00ad])")      # U+00AD not at a line end


def _clean(s: str) -> str:
    s = re.sub(r"\u00ad[ \t]*\n", "", s)     # soft hyphen at a line break: one word
    s = s.replace("\u00ad", "")              # soft hyphen
    s = re.sub(r"(\w)-\n(\w)", r"\1\2", s)    # re-join hyphenated line breaks
    s = _WS.sub(" ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


# ---- Arabic in PDFs -------------------------------------------------------------------
# Some generators (reshaper + bidi pipelines, many report tools) store Arabic as shaped
# presentation-form glyphs in VISUAL order. MuPDF reorders the letters back to logical order,
# but it also reverses digit runs ("15 نونبر 2026" comes out "٥١ نونبر ٦٢٠٢", a phone
# "+212 5 39 00 00 00" as "00 00 00 39 5 212+"), and expanding the lam-alef ligatures itself
# swaps their two letters ("للأشغال" -> "لألشغال"). So: extract with ligatures preserved and
# NFKC-normalise ourselves, and on pages that contain presentation forms repair the numbers.
_AR_PRESENTATION = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")
_AR_LETTER = r"[\u0621-\u064A\u066E-\u06D3\u06FA-\u06FF\uFB50-\uFDFF\uFE70-\uFEFF]"
_AR_DIGIT_RUN = re.compile(r"[\u0660-\u0669\u06F0-\u06F9](?:[\u0660-\u0669\u06F0-\u06F9/.,:\-]*[\u0660-\u0669\u06F0-\u06F9])?")
_NUM_TOKENS_BEFORE_AR = re.compile(r"(?<![\w.,])\d[\d.,]*(?: \d[\d.,]*)+\+?(?=[\s:./\-–()]*" + _AR_LETTER + r")")
_SCRIPT_GAP = re.compile(r"(?<=" + _AR_LETTER + r")(?=[A-Za-z0-9\u00C0-\u024F])|(?<=[A-Za-z0-9\u00C0-\u024F])(?=" + _AR_LETTER + r")")


def _swap_number_tokens(m) -> str:
    toks = m.group(0).split(" ")
    plus = toks[-1].endswith("+")
    if plus:
        toks[-1] = toks[-1][:-1]
    return ("+" if plus else "") + " ".join(reversed(toks))


def _fix_visual_arabic(line: str) -> str:
    """Repairs one extracted line of a visual-order Arabic PDF page (see above)."""
    line = _AR_DIGIT_RUN.sub(lambda m: m.group(0)[::-1], line)
    return _NUM_TOKENS_BEFORE_AR.sub(_swap_number_tokens, line)


def _pdf_line(spans: list[str], visual_rtl: bool) -> str:
    t = "".join(spans)
    if visual_rtl:
        t = _fix_visual_arabic(t)
    t = unicodedata.normalize("NFKC", t)       # presentation forms, ligatures -> plain letters
    return _SCRIPT_GAP.sub(" ", t)              # "الخاصة42/2026" -> "الخاصة 42/2026"


_LTR_RUN = re.compile(r"[%$€£]?[A-Za-z0-9\u00C0-\u024F\u0660-\u0669\u06F0-\u06F9](?:[A-Za-z0-9\u00C0-\u024F\u0660-\u0669\u06F0-\u06F9 .,/:%+\-]*[A-Za-z0-9\u00C0-\u024F\u0660-\u0669\u06F0-\u06F9])?%?")   # keeps "1.5%" whole
_AR_WORD = re.compile(_AR_LETTER + r"+")


def _arabic_score(t: str) -> int:
    """Evidence of logical letter order: the article starts words, ta marbuta / alif maqsura
    end them (reversed text shows the opposite)."""
    words = _AR_WORD.findall(t)
    good = sum(w.startswith("ال") for w in words) + sum(w.endswith(("ة", "ى")) for w in words)
    bad = sum(w.endswith("لا") for w in words) + sum(w.startswith(("ة", "ى")) for w in words)
    return good - bad


def _same_baseline(a, b) -> bool:
    """Two line boxes that touch side by side on one baseline: runs of ONE visual line
    (bidi runs). Separate layout items on a baseline (left/right header, a date column)
    keep a visible gap and stay separate lines."""
    height = min(a[3] - a[1], b[3] - b[1])
    v = min(a[3], b[3]) - max(a[1], b[1])
    gap = max(a[0] - b[2], b[0] - a[2])
    return v > 0.6 * height and -1.0 < gap < 0.35 * height


def _arabic_cell(t: str) -> str:
    """Table cells are assembled from characters sorted left to right, i.e. VISUAL order for
    Arabic. Both readings are built (the flipped one reverses the raw glyphs, so a lam-alef
    ligature stays whole, then keeps Latin and digit runs left-to-right) and the one whose
    words look like Arabic wins: words start with the article "ال", reversed words end in "لا"."""
    keep = unicodedata.normalize("NFKC", t)
    if not _AR_WORD.search(keep):
        return keep
    flipped = unicodedata.normalize("NFKC", _LTR_RUN.sub(lambda m: m.group(0)[::-1], t[::-1]))
    return flipped if _arabic_score(flipped) > _arabic_score(keep) else keep


def _cell(v) -> str:
    if v is None:
        return ""
    s = str(v).replace("\n", " ").strip()
    return _WS.sub(" ", s)


# ---------------------------------------------------------------- PDF

def _pdf(data, report: ParseReport) -> Iterator[Block]:
    import pymupdf

    if isinstance(data, Path):
        doc = pymupdf.open(str(data))
    else:
        doc = pymupdf.open(stream=_read_bytes(data), filetype="pdf")
    try:
        report.pages += doc.page_count
        body_size = _pdf_body_font_size(doc)
        for pno in range(doc.page_count):
            page = doc.load_page(pno)
            yield from _pdf_page(page, pno + 1, body_size, report)
            del page
            if pno % 20 == 19:
                pymupdf.TOOLS.store_shrink(100)   # drop MuPDF's object cache
    finally:
        doc.close()
        pymupdf.TOOLS.store_shrink(100)


def _pdf_body_font_size(doc) -> float:
    """Most common font size over the first pages = body text size."""
    counts: dict[float, int] = {}
    for pno in range(min(doc.page_count, 5)):
        for b in doc.load_page(pno).get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                for sp in line["spans"]:
                    sz = round(sp["size"], 1)
                    counts[sz] = counts.get(sz, 0) + len(sp["text"])
    return max(counts, key=counts.get) if counts else 10.0


def _pdf_page(page, pno: int, body_size: float, report: ParseReport) -> Iterator[Block]:
    import pymupdf

    tables = []
    try:
        tables = list(page.find_tables().tables)
    except Exception:
        tables = []
    tboxes = [t.bbox for t in tables]

    def in_table(bbox) -> bool:
        x0, y0, x1, y1 = bbox
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        return any(tx0 <= cx <= tx1 and ty0 <= cy <= ty1 for tx0, ty0, tx1, ty1 in tboxes)

    items: list[tuple[float, Block]] = []
    d = page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_LIGATURES)
    visual_rtl = any(_AR_PRESENTATION.search(sp["text"]) for b in d["blocks"] if b.get("type") == 0
                     for line in b["lines"] for sp in line["spans"])
    any_text = False
    for b in d["blocks"]:
        if b.get("type") != 0 or in_table(b["bbox"]):
            continue
        lines, sizes, bold = [], [], True
        prev_box = None
        for line in b["lines"]:
            t = _pdf_line([sp["text"] for sp in line["spans"]], visual_rtl)
            box = line["bbox"]
            if prev_box is not None and lines and _same_baseline(prev_box, box):
                # bidi runs of one visual line ("التاريخ: 12" | " أيار 2026") come as separate
                # lines, in reading order: glue them back (touching runs without a space)
                gap = max(prev_box[0] - box[2], box[0] - prev_box[2])
                glue = "" if gap < 1.5 or lines[-1][-1:].isspace() or t[:1].isspace() else " "
                lines[-1] = lines[-1] + glue + t
                prev_box = (min(prev_box[0], box[0]), min(prev_box[1], box[1]),
                            max(prev_box[2], box[2]), max(prev_box[3], box[3]))
                t = ""
            elif t.strip():
                prev_box = box
            if t.strip():
                lines.append(t)
            if line["spans"]:
                for sp in line["spans"]:
                    if sp["text"].strip():
                        sizes.append(sp["size"])
                        bold = bold and bool(sp["flags"] & 16)
        # PDFs whose font shares one glyph for "-" and U+00AD (Arial, many Word exports) give a
        # *visible* hyphen as U+00AD: inside a line it is a real hyphen ("on-device", "200701684-0836");
        # at a line end it splits a word, like "-\n" (handled in _clean)
        text = _clean(_SOFT_IN_LINE.sub("-", "\n".join(lines)))
        if not text:
            continue
        any_text = True
        size = max(sizes) if sizes else body_size
        short = len(text) < 160 and "\n" not in text.strip()
        if short and (size >= body_size * 1.18 or (bold and size >= body_size * 0.98 and len(text) < 100)):
            level = 1 if size >= body_size * 1.5 else 2 if size >= body_size * 1.18 else 3
            items.append((b["bbox"][1], Block("heading", text, pno, level=level)))
        else:
            items.append((b["bbox"][1], Block("text", text, pno)))

    for t in tables:
        try:
            raw = t.extract()
        except Exception:
            continue
        rows = [[_SCRIPT_GAP.sub(" ", _arabic_cell(_cell(c))) for c in r] for r in raw if any(c for c in r)]
        if not rows:
            continue
        any_text = True
        header = None
        if getattr(t, "header", None) is not None and t.header.names and not t.header.external:
            header = [_SCRIPT_GAP.sub(" ", _arabic_cell(_cell(c))) for c in t.header.names]
            if rows and rows[0] == header:
                rows = rows[1:]
        items.append((t.bbox[1], Block("table", "", pno, header=header, rows=rows)))

    text_chars = sum(len(b.text) + sum(len(c) for r in b.rows for c in r) for _, b in items)
    # Broken Arabic font mappings can leave an apparently full but unusable
    # text layer. Prefer a successful OCR recovery, retaining native fallback.
    sample = "".join(b.text for _, b in items)[:6000]
    broken = (len(re.findall(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]", sample)) >= 8
              and bool(re.search(r"[\u0600-\u06ff\ufb50-\ufdff\ufe70-\ufeff]", sample)))
    if broken or (text_chars < 40 and (not any_text or page.get_images(full=False))):
        ocr_blocks = list(_ocr_page(page, pno, report))   # a scan, maybe with a printed page number
        if ocr_blocks:
            yield from ocr_blocks
            return
    if not any_text:
        report.pages_without_text += 1
    items.sort(key=lambda it: it[0])
    for _, blk in items:
        yield blk


# ---------------------------------------------------------------- OCR (optional)

def _ocr_page(page, pno: int, report: ParseReport, scale_to: int | None = None) -> Iterator[Block]:
    from . import ocr
    import pymupdf

    if not report.allow_ocr or not ocr.available():
        return
    if scale_to:                                # image file: native resolution, capped
        r = page.rect
        z = min(1.0, scale_to / max(r.width, r.height, 1))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(z, z), colorspace=pymupdf.csGRAY)
    else:
        pix = page.get_pixmap(dpi=ocr.dpi(), colorspace=pymupdf.csGRAY)
    png = pix.tobytes("png")
    del pix
    text = ocr.ocr_png(png)
    paras = [_clean(_SCRIPT_GAP.sub(" ", unicodedata.normalize("NFKC", t))) for t in ocr.paragraphs(text)]
    paras = [t for t in paras if t]
    if not paras:
        return
    report.pages_ocr += 1
    for t in paras:
        short = len(t) < 90 and "\n" not in t and not t.endswith((".", ":", ";", ","))
        yield Block("heading" if short and t.isupper() else "text", t, pno, level=2 if short else 0)


def _image(data, ext: str, report: ParseReport) -> Iterator[Block]:
    """Photos, screenshots, faxes (multi-page TIFF): OCR when available."""
    import pymupdf

    raw = data.read_bytes() if isinstance(data, Path) else _read_bytes(data)
    doc = pymupdf.open(stream=raw, filetype=ext.lstrip("."))
    try:
        for pno in range(doc.page_count):
            report.pages += 1
            blocks = list(_ocr_page(doc.load_page(pno), pno + 1, report, scale_to=5000))
            if blocks:
                yield from blocks
            else:
                report.pages_without_text += 1
    finally:
        doc.close()


# ---------------------------------------------------------------- DOCX

_HEADING_STYLE = re.compile(r"^(heading|titre|title)\s*(\d*)", re.I)


def _docx(data) -> Iterator[Block]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(_open_binary(data))
    for el in d.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(el, d)
            text = _clean(p.text)
            if not text:
                continue
            m = _HEADING_STYLE.match(p.style.name or "") if p.style is not None else None
            if m:
                yield Block("heading", text, level=int(m.group(2) or 1))
            else:
                yield Block("text", text)
        elif tag == "tbl":
            t = Table(el, d)
            rows = []
            for r in t.rows:
                cells, prev = [], None
                for c in r.cells:          # merged cells repeat: de-duplicate neighbours
                    if prev is not None and c._tc is prev:
                        continue
                    prev = c._tc
                    cells.append(_cell(c.text))
                if any(cells):
                    rows.append(cells)
            if rows:
                yield Block("table", "", header=rows[0], rows=rows[1:])


# ---------------------------------------------------------------- XLSX

_COLUMN_YEAR = re.compile(r"(?:19|20)\d\d(?:\s*[-/–]\s*(?:\d{4}|\d{2}))?")


def column_header(row):
    """Recognize fiscal periods or a row of short textual column names."""
    filled = [c.strip() for c in row if c.strip()]
    years = sum(bool(_COLUMN_YEAR.fullmatch(c)) for c in filled)
    return (years >= 2 and years >= len(filled) - 1) or (
        len(filled) >= 3 and all(len(c) <= 64 and re.search(r"[^\W\d_]", c) for c in filled))


def _xlsx(data) -> Iterator[Block]:
    import openpyxl

    wb = openpyxl.load_workbook(_open_binary(data), read_only=True, data_only=True)
    try:
        for ws in wb.worksheets:
            yield Block("heading", f"Feuille : {ws.title}", level=1)
            header, batch = None, []
            for row in ws.iter_rows(values_only=True):
                cells = [_cell(v) for v in row]
                while cells and not cells[-1]:
                    cells.pop()
                if not any(cells):
                    continue
                if header is None:
                    header = cells
                    continue
                # Reports often begin with a title and explanatory notes.
                # Switch once to the real header and carry it across batches.
                if sum(bool(c) for c in header) <= 1 and column_header(cells):
                    if batch:
                        yield Block("table", "", header=header, rows=batch)
                    else:
                        yield Block("text", " | ".join(header))
                    header, batch = cells, []
                    continue
                batch.append(cells)
                if len(batch) >= 200:      # bounded memory on huge sheets
                    yield Block("table", "", header=header, rows=batch)
                    batch = []
            if batch:
                yield Block("table", "", header=header, rows=batch)
    finally:
        wb.close()


# ---------------------------------------------------------------- PPTX

def _pptx(data) -> Iterator[Block]:
    from pptx import Presentation

    prs = Presentation(_open_binary(data))
    for i, slide in enumerate(prs.slides, 1):
        title = slide.shapes.title.text if slide.shapes.title is not None and slide.shapes.title.has_text_frame else ""
        yield Block("heading", _clean(title) or f"Diapositive {i}", page=i, level=2)
        for sh in slide.shapes:
            if sh.has_text_frame and sh != slide.shapes.title:
                t = _clean(sh.text_frame.text)
                if t:
                    yield Block("text", t, page=i)
            elif getattr(sh, "has_table", False) and sh.has_table:
                rows = [[_cell(c.text) for c in r.cells] for r in sh.table.rows]
                if rows:
                    yield Block("table", "", page=i, header=rows[0], rows=rows[1:])
        if slide.has_notes_slide:
            n = _clean(slide.notes_slide.notes_text_frame.text)
            if n:
                yield Block("text", n, page=i)


# ---------------------------------------------------------------- Markdown / text

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_PAGE_MARK = re.compile(r"<!--\s*page:\s*(\d+)\s*-->")
_HTML_TABLE = re.compile(r"<table.*?</table>", re.S | re.I)


def _markdown(text: str, report: ParseReport) -> Iterator[Block]:
    """Markdown (also plain text and OCR output with <!-- page:N --> markers and HTML tables)."""
    page = None
    pos = 0
    # split out HTML tables so they become structured table blocks
    parts: list[tuple[str, str]] = []
    for m in _HTML_TABLE.finditer(text):
        parts.append(("md", text[pos:m.start()]))
        parts.append(("html_table", m.group(0)))
        pos = m.end()
    parts.append(("md", text[pos:]))

    for kind, chunk in parts:
        if kind == "html_table":
            rows = _html_table_rows(chunk)
            if rows:
                yield Block("table", "", page=page, header=rows[0], rows=rows[1:])
            continue
        para: list[str] = []
        md_table: list[list[str]] = []

        def flush_para():
            if para:
                t = _clean("\n".join(para))
                para.clear()
                if t:
                    return Block("text", t, page=page)
            return None

        def flush_table():
            if md_table:
                rows = [r for r in md_table if not all(re.fullmatch(r":?-{2,}:?", c or "-") for c in r)]
                md_table.clear()
                if rows:
                    return Block("table", "", page=page, header=rows[0], rows=rows[1:])
            return None

        for line in chunk.splitlines():
            pm = _PAGE_MARK.search(line)
            if pm:
                for b in (flush_para(), flush_table()):
                    if b:
                        yield b
                page = int(pm.group(1))
                report.pages = max(report.pages, page)
                continue
            s = line.strip()
            hm = _MD_HEADING.match(s)
            if hm:
                for b in (flush_para(), flush_table()):
                    if b:
                        yield b
                yield Block("heading", _clean(hm.group(2)), page=page, level=len(hm.group(1)))
            elif s.startswith("|") and s.endswith("|") and s.count("|") >= 2:
                b = flush_para()
                if b:
                    yield b
                md_table.append([_cell(c) for c in s.strip("|").split("|")])
            elif not s:
                for b in (flush_para(), flush_table()):
                    if b:
                        yield b
            else:
                b = flush_table()
                if b:
                    yield b
                para.append(line)
        for b in (flush_para(), flush_table()):
            if b:
                yield b


class _TableHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._row is not None and self._cell is not None:
            self._row.append(_cell("".join(self._cell)))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if any(self._row):
                self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def _html_table_rows(fragment: str) -> list[list[str]]:
    p = _TableHTML()
    p.feed(fragment)
    return p.rows


class _Text(HTMLParser):
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}

    def __init__(self):
        super().__init__()
        self.out: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.out.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.out.append(data)


def _html_to_text(s: str) -> str:
    # keep tables as HTML so the markdown parser turns them into table blocks
    tables = []

    def keep(m):
        tables.append(m.group(0))
        return f"\n\x00T{len(tables) - 1}\x00\n"

    s = _HTML_TABLE.sub(keep, s)
    p = _Text()
    p.feed(s)
    out = html.unescape("".join(p.out))
    return re.sub(r"\x00T(\d+)\x00", lambda m: tables[int(m.group(1))], out)


# ---------------------------------------------------------------- CSV / JSON

def _csv(text: str, delimiter: str | None) -> Iterator[Block]:
    import csv

    sample = text[:4096]
    if delimiter is None:
        try:
            delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    header, batch = None, []
    for row in reader:
        cells = [_cell(c) for c in row]
        if not any(cells):
            continue
        if header is None:
            header = cells
            continue
        batch.append(cells)
        if len(batch) >= 200:
            yield Block("table", "", header=header, rows=batch)
            batch = []
    if batch:
        yield Block("table", "", header=header, rows=batch)


def _olmocr_markdown(obj: dict) -> str | None:
    """olmOCR's native (Dolma) record: {"text": ..., "attributes": {"pdf_page_numbers":
    [[start, end, page], ...]}} -> Markdown with page markers (None if not that shape)."""
    text = obj.get("text")
    spans = (obj.get("attributes") or {}).get("pdf_page_numbers")
    if not isinstance(text, str):
        return None
    if not isinstance(spans, list) or not spans:
        return text if obj.get("source") == "olmocr" or "attributes" in obj else None
    parts = []
    for span in spans:
        try:
            a, b, page = int(span[0]), int(span[1]), int(span[2])
        except (TypeError, ValueError, IndexError):
            continue
        parts.append(f"<!-- page:{page} -->\n{text[a:b]}")
    return "\n".join(parts) if parts else text


def _json(text: str, report: ParseReport) -> Iterator[Block]:
    obj = json.loads(text)
    if isinstance(obj, dict):
        md = _olmocr_markdown(obj)
        if md is not None:
            yield from _markdown(md, report)
            return
    # olmOCR service output: {"markdown": "...<!-- page:N -->..."} or {"pages":[{"n","text"}]}
    if isinstance(obj, dict) and isinstance(obj.get("markdown"), str):
        yield from _markdown(obj["markdown"], report)
        return
    if isinstance(obj, dict) and isinstance(obj.get("pages"), list) and obj["pages"] and "text" in obj["pages"][0]:
        md = "\n".join(f"<!-- page:{p.get('n', i + 1)} -->\n{p['text']}" for i, p in enumerate(obj["pages"]))
        yield from _markdown(md, report)
        return

    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                yield from walk(v, path + [str(k)])
        elif isinstance(o, list):
            for i, v in enumerate(o):
                yield from walk(v, path + [str(i)])
        elif o is not None and str(o).strip():
            yield f"{'.'.join(path)}: {o}"

    lines = list(walk(obj, []))
    for i in range(0, len(lines), 40):
        yield Block("text", "\n".join(lines[i:i + 40]))


# ---------------------------------------------------------------- ZIP

def _zip(data, report: ParseReport) -> Iterator[Block]:
    with zipfile.ZipFile(_open_binary(data)) as z:
        if len(z.infolist()) > report.max_archive_members or sum(
                info.file_size for info in z.infolist()) > report.max_archive_bytes:
            raise ValueError("archive expansion budget exceeded")
        for info in z.infolist():
            if info.is_dir():
                continue
            ext = Path(info.filename).suffix.lower()
            if ext not in SUPPORTED or ext == ".zip" or info.file_size > MAX_ZIP_MEMBER_BYTES:
                report.skipped.append(info.filename)
                continue
            with z.open(info) as f:
                payload = f.read()
            try:   # materialise one member at a time so a corrupt one is skipped cleanly
                blocks = list(parse(info.filename, payload, report))
            except Exception as e:  # noqa: BLE001 - corrupt member must not kill the archive
                report.skipped.append(f"{info.filename} ({type(e).__name__})")
                continue
            del payload
            yield Block("heading", f"Fichier : {info.filename}", level=1)
            yield from blocks
