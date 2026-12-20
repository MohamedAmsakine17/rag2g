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
        if name == "ingest":
            sp.add_argument("paths", nargs="+", type=Path)
            sp.add_argument("--force", action="store_true", help="re-index even if unchanged")
            sp.add_argument("--no-ocr", action="store_true",
                            help="leave scans to your own OCR (e.g. olmOCR): report them, do not run Tesseract")
        if name == "query":
            sp.add_argument("question")
            sp.add_argument("--top-k", type=int, default=5)
            sp.add_argument("--mode", default="graph", choices=["graph", "hybrid", "bm25", "dense"])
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

    from .engine import QueryOptions, default_engine
    from .parsing import SUPPORTED

    eng = default_engine()
    if a.cmd == "ingest":
        files = []
        for path in a.paths:
            files += sorted(f for f in path.rglob("*") if f.is_file()) if path.is_dir() else [path]
        for f in files:
            if f.suffix.lower() not in SUPPORTED:
                continue
            r = eng.ingest(a.tenant, a.collection, f.name, f, doc_key=str(f), force=a.force, ocr=not a.no_ocr)
            print(f"{r.status:11s} {r.chunks:5d} chunks  {r.seconds:6.1f}s  {f}"
                  + (f"  ({r.pages_without_text} pages need OCR)" if r.pages_without_text else "")
                  + (f"  ({r.pages_ocr} pages OCR'd)" if r.pages_ocr else "")
                  + (f"  ERROR {r.error}" if r.error else ""))
        col = eng.collection(a.tenant, a.collection)
        col.graph()
        print(json.dumps(col.stats()))
    elif a.cmd == "query":
        r = eng.query(a.tenant, a.collection, a.question,
                      QueryOptions(top_k=a.top_k, mode=a.mode, alt_queries=a.alt, files=a.files))
        if a.json:
            print(json.dumps(r, ensure_ascii=False, indent=2))
        else:
            print(f"({r['took_ms']} ms, entities: {[e['label'] for e in r['entities']]})\n")
            print(r["context"] or r.get("error", "no result"))
    elif a.cmd == "stats":
        col = eng.collection(a.tenant, a.collection, create=False)
        print(json.dumps(col.stats() if col else {"error": "collection not found"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
