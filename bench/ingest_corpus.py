"""Ingest the corpus into tenant 'bench' / collection given on argv, report time + memory."""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import psutil  # noqa: E402

from bench.corpus import files_for  # noqa: E402
from rag2g.engine import default_engine  # noqa: E402


def mem():
    m = psutil.Process().memory_info()
    peak = getattr(m, "peak_wset", 0) or 0
    return m.rss / 2**20, peak / 2**20


def main():
    collection = sys.argv[1] if len(sys.argv) > 1 else "docintel"
    t0 = time.time()
    eng = default_engine(os.environ.get("RAG_DATA_DIR", "data"))
    print(f"engine loaded in {time.time() - t0:.1f}s  rss={mem()[0]:.0f}MB peak={mem()[1]:.0f}MB")
    eng.drop_collection("bench", collection)
    total_chunks = 0
    t1 = time.time()
    for key, name, path in files_for(collection):
        r = eng.ingest("bench", collection, name, path, doc_key=key)
        total_chunks += r.chunks
        rss, peak = mem()
        print(f"  {key} {name[:42]:42s} {r.status:9s} chunks={r.chunks:4d} ents={r.entities:4d} "
              f"no_text_pages={r.pages_without_text:2d} {r.seconds:6.2f}s rss={rss:.0f}MB"
              + (f" ERR {r.error}" if r.error else ""))
    col = eng.collection("bench", collection)
    tg = time.time()
    col.graph()
    print(f"graph built in {time.time() - tg:.2f}s")
    print(f"ingested {total_chunks} chunks in {time.time() - t1:.1f}s; stats={col.stats()}")
    rss, peak = mem()
    print(f"FINAL rss={rss:.0f}MB peak={peak:.0f}MB")


if __name__ == "__main__":
    main()
