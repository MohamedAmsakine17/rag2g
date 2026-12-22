"""CLI:  rag2g ui | serve | mcp | ingest | query | stats | download-model

  rag2g ui                                              # web UI in your browser
  rag2g ingest --collection docs  ./folder file.pdf ...
  rag2g query  --collection docs  "Quel est le montant du marché ?" --top-k 5
  rag2g serve  --port 8090                              # HTTP API + web UI
  rag2g mcp                                             # MCP server (stdio) for AI agents
(`python -m rag2g ...` works the same.)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rag2g", description="Graph RAG that fits in 2 GB of RAM")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name, hlp in (("serve", "run the HTTP API and web UI"), ("ui", "run the web UI and open it in the browser")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("--host", default="127.0.0.1")
        s.add_argument("--port", type=int, default=8090)

    m = sub.add_parser("mcp", help="run the MCP server on stdio, for AI agents (Claude, Cursor, ...)")
    m.add_argument("--tenant", default=None)
    m.add_argument("--collection", default=None, help="default collection (else: the only one, or ask)")

    sub.add_parser("download-model", help="download the default embedding model now (else: on first run)")

    for name in ("ingest", "query", "stats"):
        sp = sub.add_parser(name)
        sp.add_argument("--tenant", default="default")
        sp.add_argument("--collection", required=True)
        sp.add_argument("--lexical-only", action="store_true", help="use BM25 without loading an embedding model")
        if name == "ingest":
            sp.add_argument("paths", nargs="+", type=Path)
            sp.add_argument("--force", action="store_true", help="re-index even if unchanged")
            sp.add_argument("--no-ocr", action="store_true",
                            help="leave scans to your own OCR (e.g. olmOCR): report them, do not run Tesseract")
        if name == "query":
            sp.add_argument("question")
            sp.add_argument("--top-k", type=int, default=5)
            sp.add_argument("--mode", choices=["graph", "lexical_graph", "hybrid", "bm25", "dense"])
            sp.add_argument("--adaptive", action="store_true", help="rerank by document and passage evidence")
            sp.add_argument("--compact", action="store_true", help="short verbatim agent context for unchecked queries")
            sp.add_argument("--verify", action="store_true", help="withhold passages with insufficient evidence")
            sp.add_argument("--answer-boost", type=float, default=0.0,
                            help="hybrid and graph bonus for passages matching the answer type (0 to 1)")
            sp.add_argument("--json", action="store_true")
            sp.add_argument("--alt", action="append", default=[],
                            help="another phrasing or a translation of the question (repeatable)")
            sp.add_argument("--files", action="append", default=[],
                            help="only files matching this glob, e.g. 'cv_*' (repeatable)")
    a = p.parse_args(argv)

    if a.cmd in ("serve", "ui"):
        from .api import serve
        if a.cmd == "ui":
            import threading
            import webbrowser
            threading.Timer(2.5, lambda: webbrowser.open(f"http://{a.host}:{a.port}/")).start()
        serve(a.host, a.port)
        return 0
    if a.cmd == "mcp":
        from .mcp_server import main as mcp_main
        mcp_main(a.tenant, a.collection)
        return 0
    if a.cmd == "download-model":
        from .paths import download_model
        print(download_model())
        return 0

    from .engine import default_engine

    lexical = a.lexical_only or a.cmd == "stats" or (a.cmd == "query" and a.mode in ("bm25", "lexical_graph"))
    eng = default_engine(lexical_only=True if lexical else None)
    try:
        return _run(eng, a)
    except (ValueError, OSError) as exc:
        print(f"rag2g: {exc}", file=sys.stderr)
        return 1
    finally:
        eng.close()


def _run(eng, a):
    from .engine import QueryOptions
    from .parsing import SUPPORTED

    failed = False
    if a.cmd == "ingest":
        files = []
        for path in a.paths:
            files += sorted(f for f in path.rglob("*") if f.is_file()) if path.is_dir() else [path]
        for f in files:
            if f.suffix.lower() not in SUPPORTED:
                continue
            r = eng.ingest(a.tenant, a.collection, f.name, f, doc_key=str(f), force=a.force, ocr=not a.no_ocr)
            failed |= r.status == "error"
            print(f"{r.status:11s} {r.chunks:5d} chunks  {r.seconds:6.1f}s  {f}"
                  + (f"  ({r.pages_without_text} pages need OCR)" if r.pages_without_text else "")
                  + (f"  ({r.pages_ocr} pages OCR'd)" if r.pages_ocr else "")
                  + (f"  ERROR {r.error}" if r.error else ""))
        col = eng.collection(a.tenant, a.collection)
        if eng.embedder is not None and not eng.limits.max_graph_nodes:
            col.graph()
        print(json.dumps(col.stats()))
    elif a.cmd == "query":
        r = eng.query(a.tenant, a.collection, a.question,
                      QueryOptions(top_k=a.top_k, mode=a.mode or eng.default_mode,
                                   adaptive=a.adaptive, verify=a.verify, compact=a.compact, answer_boost=a.answer_boost,
                                   alt_queries=a.alt, files=a.files))
        if a.json:
            # JSON escapes keep redirected output portable across Windows code pages.
            print(json.dumps(r, ensure_ascii=sys.stdout.encoding.lower() != "utf-8", indent=2))
        else:
            if a.verify:
                v = r["verification"]
                print(f"{v['decision']} ({v['confidence']} evidence match, {v['reason']})")
            print(f"({r['took_ms']} ms, entities: {[e['label'] for e in r['entities']]})\n")
            print(r["context"] or r.get("error", "no result"))
    elif a.cmd == "stats":
        col = eng.collection(a.tenant, a.collection, create=False)
        print(json.dumps(col.stats() if col else {"error": "collection not found"}))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
