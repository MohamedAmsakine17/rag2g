"""rag2g with its defaults (graph mode, top 5, no translations).
usage: python bench/compare/run_rag2g.py <corpus_dir> <questions.json> <out_dir>"""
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
eng = default_engine(Path(tempfile.mkdtemp(prefix="rag2g_cmp_")))


def index(files):
    for f in files:
        r = eng.ingest("bench", "cmp", f.name, f, doc_key=f.name)
        if r.status not in ("indexed", "unchanged"):
            print("  ", r.status, f.name, r.error or "")
    eng.collection("bench", "cmp").graph()


def search(q):
    r = eng.query("bench", "cmp", q, QueryOptions(top_k=5))
    return [(c["doc_key"], (c["section"] + "\n" + c["text"])) for c in r["chunks"]]


run("rag2g", "rag2g default: graph mode, granite-embedding-97m-r2 int8 ONNX, SQLite FTS5 + sqlite-vec",
    corpus, questions, out_dir, index, search, T0)
