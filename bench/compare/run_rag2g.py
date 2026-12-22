"""rag2g with its defaults (graph mode, top 5, no translations).
usage: python bench/compare/run_rag2g.py <corpus_dir> <questions.json> <out_dir> [--adaptive] [--hybrid|--lexical-graph]"""
import sys
import tempfile
import time
from pathlib import Path

T0 = time.time()
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import run  # noqa: E402

from rag2g.engine import QueryOptions, default_engine  # noqa: E402

corpus, questions, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
adaptive = "--adaptive" in sys.argv[4:]
mode = "lexical_graph" if "--lexical-graph" in sys.argv[4:] else "hybrid" if "--hybrid" in sys.argv[4:] else "graph"
eng = default_engine(Path(tempfile.mkdtemp(prefix="rag2g_cmp_")), lexical_only=mode == "lexical_graph")


def index(files):
    for f in files:
        r = eng.ingest("bench", "cmp", f.name, f, doc_key=f.name)
        if r.status not in ("indexed", "unchanged"):
            print("  ", r.status, f.name, r.error or "")
    if mode != "hybrid":
        eng.collection("bench", "cmp").graph()


def search(q):
    r = eng.query("bench", "cmp", q, QueryOptions(top_k=5, adaptive=adaptive, mode=mode))
    return [(c["doc_key"], (c["section"] + "\n" + c["text"])) for c in r["chunks"]]


encoder = "SQLite FTS5" if mode == "lexical_graph" else "granite-embedding-97m-r2 int8 ONNX, SQLite FTS5 + sqlite-vec"
run("rag2g" + ("_adaptive" if adaptive else "") + ("_" + mode if mode != "graph" else ""),
    "rag2g " + ("adaptive" if adaptive else "default") + f": {mode} mode, {encoder}",
    corpus, questions, out_dir, index, search, T0)
