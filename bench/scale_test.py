"""Scale test: does RAM stay flat as the index grows, and what do queries cost?

Inserts N synthetic chunks (text sampled from the real corpus + unique IDs/amounts so the
entity graph grows realistically). The embedder is bypassed at ingest (real embedding of
200k chunks takes hours on CPU; ingestion throughput is a time cost, not a memory one):
each vector mixes two REAL chunk embeddings of the corpus plus noise, so the vector space is
clustered like real data (an approximate-search experiment needs that to measure recall).
Queries use the real embedder and the real evaluation questions.

usage: python bench/scale_test.py <data_dir> <n_chunks> [reuse]
       reuse: keep the inserted chunks, rebuild the graph and run the queries only
"""
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rag2g  # noqa: E402,F401  (must come before numpy: pins OpenBLAS to 1 thread)
import numpy as np  # noqa: E402
import psutil  # noqa: E402

from rag2g.chunking import Chunk  # noqa: E402
from rag2g.embed import load_default_embedder, to_int8  # noqa: E402
from rag2g.engine import QueryOptions, RagEngine  # noqa: E402
from rag2g.extract import EntityExtractor  # noqa: E402
from rag2g.store import Collection  # noqa: E402

P = psutil.Process()
ROOT = Path(__file__).resolve().parent.parent


def mem() -> str:
    m = P.memory_info()
    return f"rss={m.rss / 2**20:.0f}MB peak={getattr(m, 'peak_wset', 0) / 2**20:.0f}MB"


def main():
    data_dir, n = Path(sys.argv[1]), int(sys.argv[2])
    reuse = len(sys.argv) > 3 and sys.argv[3] == "reuse"
    emb = load_default_embedder()
    src = Collection(ROOT / "data/bench/dev", emb.dim, emb.name)    # real corpus, real vectors
    ids = [r[0] for r in src.db.execute("SELECT id FROM chunks ORDER BY id")]
    rows = src.get_chunks(ids)
    vecs = src.vectors(ids)
    texts = [rows[i].text for i in ids]
    base = np.stack([vecs[i] for i in ids]).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    src.close()
    print(f"{len(texts)} source chunks; start {mem()}")

    eng = RagEngine(data_dir, emb, EntityExtractor())
    if not reuse:
        eng.drop_collection("scale", "big")
    col = eng.collection("scale", "big")
    if reuse:
        import shutil
        shutil.rmtree(col.folder / "graph", ignore_errors=True)
        n = 0
    ext = eng.extractor
    rng = random.Random(7)
    nprng = np.random.default_rng(7)
    per_doc = 500
    t0 = time.time()
    for d in range(n // per_doc):
        chunks, ents = [], []
        a = nprng.integers(0, len(texts), per_doc)
        b = nprng.integers(0, len(texts), per_doc)
        for i in range(per_doc):
            extra = (f" Référence DOS-{d:05d}-{i:04d} ; client Société Client{rng.randint(1, 5000)} SARL ; "
                     f"montant {rng.randint(1000, 9_999_999):,} DH ; dossier AO-{rng.randint(1, 20000)}/2026.")
            text = texts[a[i]][:900] + extra.replace(",", " ")
            chunks.append(Chunk(i, f"Document {d}", text, "text", i // 3 + 1, i // 3 + 1))
            ents.append(ext.extract(text))
        mix = nprng.uniform(0.6, 1.0, (per_doc, 1)).astype(np.float32)
        v = mix * base[a] + (1 - mix) * base[b] + nprng.normal(0, 0.03, (per_doc, emb.dim)).astype(np.float32)
        col.add_document(f"doc{d:05d}", f"doc{d:05d}.pdf", f"sha{d}", per_doc // 3, 0, chunks, to_int8(v), ents)
        done = (d + 1) * per_doc
        if done % 20000 == 0:
            print(f"  inserted {done:>7d} chunks  {time.time() - t0:6.0f}s  {mem()}", flush=True)
    print(f"insert done {time.time() - t0:.0f}s {mem()}  stats={col.stats()}")

    t = time.time()
    g = col.graph()
    print(f"graph build {time.time() - t:.1f}s  entities={g[0].n_entities} chunks={g[0].n_chunks} "
          f"nnz={g[0].ec.nnz}  {mem()}")

    qs = [q["q"] for f in ("questions.json", "questions_heldout.json")
          for q in json.loads((ROOT / "bench" / f).read_text(encoding="utf-8"))]
    for mode in ("bm25", "dense", "hybrid", "graph"):
        lat = []
        for q in qs[:20]:
            r = eng.query("scale", "big", q, QueryOptions(top_k=5, mode=mode))
            lat.append(r["took_ms"])
        lat.sort()
        print(f"query {mode:6s} p50={lat[len(lat) // 2]:.0f}ms max={lat[-1]:.0f}ms  {mem()}")
    print(f"FINAL {mem()}")


if __name__ == "__main__":
    main()
