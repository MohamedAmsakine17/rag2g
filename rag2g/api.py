"""HTTP API (FastAPI). One process, one worker: every extra worker would duplicate the model.

Auth: `Authorization: Bearer <RAG_SERVICE_TOKEN>` (when set).
Tenancy: `X-Tenant-Id` header (any id, e.g. a GUID); data is isolated per tenant folder.
The query body: {collection, query, topK, ...}.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import re
import threading
import time
import unicodedata
from pathlib import Path

import psutil
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, Field

from .engine import _NAME_OK, QueryOptions, RagEngine, default_engine

from . import __version__ as VERSION  # noqa: E402
_TOKEN = os.environ.get("RAG_SERVICE_TOKEN", "")
_MAX_UPLOAD = int(os.environ.get("RAG_MAX_UPLOAD_MB", "100")) * 2**20
_MEM_LIMIT = int(os.environ.get("RAG_MEMORY_LIMIT_MB", "0")) * 2**20   # 0 = no guard
# keep a copy of each uploaded file (disk only, never RAM) so the web UI can open the source
_KEEP_FILES = os.environ.get("RAG_KEEP_FILES", "1") != "0"
_UI = Path(__file__).with_name("web") / "index.html"
# served inline in the browser (PDF viewer, images, plain text); anything else is a download,
# and HTML is never rendered from our origin
_INLINE = {".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
           ".bmp": "image/bmp", ".txt": "text/plain; charset=utf-8", ".md": "text/plain; charset=utf-8",
           ".markdown": "text/plain; charset=utf-8", ".csv": "text/plain; charset=utf-8",
           ".tsv": "text/plain; charset=utf-8", ".json": "text/plain; charset=utf-8",
           ".jsonl": "text/plain; charset=utf-8"}
_ingest_gate = threading.Semaphore(1)      # one ingestion at a time keeps peak RAM bounded
_engine: RagEngine | None = None
_proc = psutil.Process()

app = FastAPI(title="rag2g — Graph RAG in 2 GB", version=VERSION)


def engine() -> RagEngine:
    global _engine
    if _engine is None:
        _engine = default_engine()
    return _engine


def auth(authorization: str = Header(default="")) -> None:
    if _TOKEN and authorization != f"Bearer {_TOKEN}":
        raise HTTPException(401, "invalid service token")


def tenant(x_tenant_id: str = Header(default="default")) -> str:
    if not _NAME_OK.match(x_tenant_id):            # it becomes a folder name
        raise HTTPException(422, f"invalid tenant id: {x_tenant_id!r}")
    return x_tenant_id


def _trim_memory() -> None:
    """Give freed heap back to the OS (glibc keeps it otherwise)."""
    gc.collect()
    if platform.system() == "Linux":
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass


@app.on_event("startup")
def _startup() -> None:
    engine()          # load the model once, before the first request


@app.get("/", include_in_schema=False)
def ui():
    """Web UI: upload files, search them, open the cited page."""
    return HTMLResponse(_UI.read_text(encoding="utf-8"), headers={"Cache-Control": "no-cache"})


@app.get("/health")
def health():
    m = _proc.memory_info()
    peak = getattr(m, "peak_wset", 0)
    if not peak and platform.system() == "Linux":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    e = engine()
    return {"status": "ok", "version": VERSION, "embedder": e.embedder.name, "dim": e.embedder.dim,
            "rss_mb": round(m.rss / 2**20, 1), "peak_mb": round(peak / 2**20, 1),
            "memory_limit_mb": _MEM_LIMIT // 2**20 or None}


# ---------------------------------------------------------------- collections & documents

@app.get("/v1/collections", dependencies=[Depends(auth)])
def list_collections(t: str = Depends(tenant)):
    e = engine()
    return [{"name": c, **e.collection(t, c).stats()} for c in e.list_collections(t)]


@app.get("/v1/collections/{collection}", dependencies=[Depends(auth)])
def collection_stats(collection: str, t: str = Depends(tenant)):
    col = _col(t, collection)
    return {"name": collection, **col.stats()}


@app.delete("/v1/collections/{collection}", dependencies=[Depends(auth)])
def drop_collection(collection: str, t: str = Depends(tenant)):
    if not engine().drop_collection(t, collection):
        raise HTTPException(404, "collection not found")
    return {"deleted": collection}


@app.get("/v1/collections/{collection}/overview", dependencies=[Depends(auth)])
def overview(collection: str, topics: int | None = None, t: str = Depends(tenant)):
    """Main topics of the collection (k-means over chunk vectors, labelled without an LLM)."""
    r = engine().overview(t, collection, topics=None if topics is None else max(1, min(topics, 30)))
    if r.get("error"):
        raise HTTPException(404, r["error"])
    return r


@app.get("/v1/collections/{collection}/documents", dependencies=[Depends(auth)])
def list_documents(collection: str, t: str = Depends(tenant)):
    return _col(t, collection).documents()


@app.post("/v1/collections/{collection}/documents", dependencies=[Depends(auth)])
def upload_document(collection: str, file: UploadFile = File(...), doc_key: str | None = Form(None),
                    metadata: str | None = Form(None), force: bool = Form(False), ocr: bool = Form(True),
                    t: str = Depends(tenant)):
    """Index one file (PDF, DOCX, XLSX, PPTX, TXT, MD, CSV, JSON incl. OCR output, HTML, ZIP).
    Re-uploading the same doc_key replaces it atomically; identical content is a no-op."""
    if _MEM_LIMIT and _proc.memory_info().rss > 0.85 * _MEM_LIMIT:
        _trim_memory()
        if _proc.memory_info().rss > 0.85 * _MEM_LIMIT:
            raise HTTPException(503, "memory budget nearly exhausted; retry later")
    data = file.file.read(_MAX_UPLOAD + 1)
    if len(data) > _MAX_UPLOAD:
        raise HTTPException(413, f"file larger than {_MAX_UPLOAD // 2**20} MB")
    try:
        meta = json.loads(metadata) if metadata else None
    except json.JSONDecodeError as ex:
        raise HTTPException(422, f"metadata is not JSON: {ex}") from ex
    name = Path(file.filename or "document").name
    with _ingest_gate:
        try:
            res = engine().ingest(t, collection, name, data, doc_key=doc_key,
                                  meta=meta, force=force, ocr=ocr)
            if _KEEP_FILES and res.status in ("indexed", "unchanged"):
                kept = _kept_file(t, collection, res.doc_key, name)
                kept.parent.mkdir(parents=True, exist_ok=True)
                for old in kept.parent.glob(kept.stem + ".*"):   # same doc_key, other extension
                    old.unlink()
                kept.write_bytes(data)
        except ValueError as ex:
            raise HTTPException(422, str(ex)) from ex
        finally:
            del data
            _trim_memory()
    if res.status == "error":
        raise HTTPException(422, res.__dict__)
    return res.__dict__


def _kept_file(t: str, collection: str, doc_key: str, name: str) -> Path:
    stem = hashlib.sha256(doc_key.encode("utf-8")).hexdigest()[:24]
    return engine().data_dir / t / collection / "files" / (stem + Path(name).suffix.lower())


@app.get("/v1/collections/{collection}/documents/{doc_key}/file", dependencies=[Depends(auth)])
def document_file(collection: str, doc_key: str, t: str = Depends(tenant)):
    """The original uploaded file (kept when RAG_KEEP_FILES=1, the default)."""
    doc = _col(t, collection).find_document(doc_key)
    if not doc:
        raise HTTPException(404, "document not found")
    kept = _kept_file(t, collection, doc_key, doc["name"])
    if not kept.exists():
        raise HTTPException(404, "original file not kept for this document")
    media = _INLINE.get(kept.suffix)
    headers = {"X-Content-Type-Options": "nosniff"}
    if media and media != "application/pdf":          # the browser's PDF viewer breaks when sandboxed
        headers["Content-Security-Policy"] = "sandbox"
    return FileResponse(kept, media_type=media or "application/octet-stream", filename=doc["name"],
                        content_disposition_type="inline" if media else "attachment", headers=headers)


@app.get("/v1/collections/{collection}/documents/{doc_key}/page/{page}.png", dependencies=[Depends(auth)])
def document_page(collection: str, doc_key: str, page: int, hl: str = "", zoom: float = 1.6,
                  t: str = Depends(tenant)):
    """One page of a kept PDF as a PNG, with the lines of `hl` (the cited passage) highlighted:
    every browser can show it, with or without a PDF viewer."""
    doc = _col(t, collection).find_document(doc_key)
    kept = _kept_file(t, collection, doc_key, doc["name"]) if doc else None
    if not kept or kept.suffix != ".pdf" or not kept.exists():
        raise HTTPException(404, "no kept PDF for this document")
    import pymupdf

    with pymupdf.open(str(kept)) as pdf:
        n_pages = pdf.page_count
        if not 1 <= page <= n_pages:
            raise HTTPException(404, f"page {page} not in 1..{n_pages}")
        p = pdf[page - 1]
        quads, top = [], ""
        for needle in _needles(hl[:3000]):
            quads += p.search_for(needle, quads=True)
        if not quads and hl:              # e.g. Arabic PDFs that store presentation forms
            quads = [pymupdf.Rect(w[:4]).quad for w in _word_pairs(p.get_text("words"), hl[:3000])]
        if quads:
            a = p.add_highlight_annot(quads)
            a.set_colors(stroke=(1.0, 0.78, 0.2))
            a.update(opacity=0.45)
            top = f"{min(q.rect.y0 for q in quads) / p.rect.height:.3f}"   # where to scroll to
        png = p.get_pixmap(matrix=pymupdf.Matrix(max(0.5, min(zoom, 3.0)), max(0.5, min(zoom, 3.0)))).tobytes("png")
    return Response(png, media_type="image/png",
                    headers={"X-Page-Count": str(n_pages), "X-Highlights": str(len(quads)), "X-Highlight-Top": top,
                             "Cache-Control": "no-cache"})


_TASHKEEL = re.compile(r"[\u064B-\u0652\u0640]")


def _norm_word(w: str) -> str:
    w = _TASHKEEL.sub("", unicodedata.normalize("NFKC", w)).casefold()
    return w.strip(".,;:!?()[]{}«»\"'“”‘’،؛؟-–—")


def _word_pairs(words: list, text: str) -> list:
    """Page words that sit next to a neighbour forming a pair of adjacent words of the passage
    (either order: right-to-left text can come out reversed). Compares NFKC forms."""
    toks = [t for t in (_norm_word(x) for x in text.split()) if t]
    pairs = {(a, b) for a, b in zip(toks, toks[1:])}
    pairs |= {(b, a) for a, b in pairs}
    idx = [(i, n) for i, n in ((i, _norm_word(w[4])) for i, w in enumerate(words)) if n]  # punctuation-only out
    keep: set[int] = set()
    for (i, a), (j, b) in zip(idx, idx[1:]):
        if (a, b) in pairs:
            keep |= {i, j}
    return [words[i] for i in sorted(keep)]


def _needles(text: str) -> list[str]:
    """Short pieces of the passage to find on the PDF page: table cells, and windows of 6 words
    (a PDF line break inside a long window would make the whole search miss)."""
    out: list[str] = []
    for line in text.splitlines():
        for cell in line.split(" | "):
            words = cell.split()
            if not words:
                continue
            if len(words) <= 8:
                if len(cell.strip()) >= 4:
                    out.append(" ".join(words))
                continue
            out += [" ".join(words[i:i + 6]) for i in range(0, len(words), 6) if len(words[i:i + 6]) >= 2]
    seen: set[str] = set()
    return [n for n in out if not (n in seen or seen.add(n))][:120]


@app.delete("/v1/collections/{collection}/documents/{doc_key}", dependencies=[Depends(auth)])
def delete_document(collection: str, doc_key: str, t: str = Depends(tenant)):
    col = _col(t, collection)
    doc = col.find_document(doc_key)
    if not col.delete_document(doc_key):
        raise HTTPException(404, "document not found")
    if doc:
        _kept_file(t, collection, doc_key, doc["name"]).unlink(missing_ok=True)
    return {"deleted": doc_key}


# ---------------------------------------------------------------- query

class QueryBody(BaseModel):
    collection: str
    query: str = Field(min_length=1, max_length=4000)
    topK: int = Field(5, ge=1, le=50)
    mode: str = Field("graph", pattern="^(graph|hybrid|bm25|dense)$")
    maxContextChars: int = Field(6000, ge=500, le=100_000)
    maxPerDoc: int = Field(3, ge=0, le=50)
    # other phrasings or translations of the question (e.g. from the agent's LLM): all are searched
    altQueries: list[str] = Field(default_factory=list, max_length=4)
    # only these files: glob patterns on file names or doc_keys, e.g. ["cv_*"]
    files: list[str] = Field(default_factory=list, max_length=20)


@app.post("/v1/query", dependencies=[Depends(auth)])
def query(body: QueryBody, t: str = Depends(tenant)):
    """Returns ranked chunks with citations and a ready-to-inject `context` string."""
    try:
        r = engine().query(t, body.collection, body.query,
                           QueryOptions(top_k=body.topK, mode=body.mode, max_context_chars=body.maxContextChars,
                                        max_per_doc=body.maxPerDoc,
                                        alt_queries=[x[:4000] for x in body.altQueries],
                                        files=[x[:200] for x in body.files]))
    except ValueError as ex:
        raise HTTPException(422, str(ex)) from ex
    if r.get("error") == "collection not found":
        raise HTTPException(404, "collection not found")
    return r


def _col(t: str, collection: str):
    try:
        col = engine().collection(t, collection, create=False)
    except ValueError as ex:
        raise HTTPException(422, str(ex)) from ex
    if col is None:
        raise HTTPException(404, "collection not found")
    return col


def serve(host: str = "127.0.0.1", port: int = 8090) -> None:
    import uvicorn

    t0 = time.time()
    engine()
    print(f"rag2g {VERSION}: model loaded in {time.time() - t0:.1f}s, rss={_proc.memory_info().rss / 2**20:.0f}MB")
    print(f"web UI: http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}/")
    uvicorn.run(app, host=host, port=port, workers=1, log_level="info")
