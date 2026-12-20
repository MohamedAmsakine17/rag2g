"""Retrieval evaluation: hit@k / MRR per category and mode, plus latency and memory.

usage: python bench/evaluate.py [collection] [k] [modes...] [--questions=file.json] [--alts=file.json]
                                [--<QueryOption>=v] [-v]
"""
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import psutil  # noqa: E402

from rag2g.engine import QueryOptions, default_engine  # noqa: E402
from rag2g.text import fold  # noqa: E402

QS: list[dict] = []
ALTS: dict[str, list[str]] = {}


def norm(s: str) -> str:
    return re.sub(r"[\s\u00a0\u202f]+", "", fold(s))


def score(q: dict, chunks: list[dict]) -> tuple[float, float]:
    """(hit, reciprocal rank) for expect-questions; (doc recall, -) for docset questions."""
    if "docs_all" in q:
        got = {c["doc_key"] for c in chunks}
        return len(got & set(q["docs_all"])) / len(q["docs_all"]), 0.0
    exp = [norm(e) for e in q["expect"]]
    for i, c in enumerate(chunks, 1):
        if q.get("docs") and c["doc_key"] not in q["docs"]:
            continue
        if any(e in norm(c["section"] + " " + c["text"]) for e in exp):
            return 1.0, 1.0 / i
    return 0.0, 0.0


def run(eng, collection: str, k: int, mode: str, verbose: bool = False, **kw) -> dict:
    per_cat: dict[str, list[tuple[float, float]]] = {}
    lat = []
    misses = []
    for q in QS:
        kk = 10 if q["cat"] == "docset" else k
        r = eng.query("bench", collection, q["q"],
                      QueryOptions(top_k=kk, mode=mode, alt_queries=ALTS.get(q["id"], []), **kw))
        lat.append(r["took_ms"])
        s = score(q, r["chunks"])
        per_cat.setdefault(q["cat"], []).append(s)
        if "lang" in q:
            per_cat.setdefault("lang:" + q["lang"], []).append(s)
        if s[0] < 1:
            misses.append((q["id"], [c["doc_key"] for c in r["chunks"]], [e["label"] for e in r["entities"]][:5]))
    out = {cat: {"hit": sum(h for h, _ in v) / len(v), "mrr": sum(m for _, m in v) / len(v), "n": len(v)}
           for cat, v in per_cat.items()}
    allv = [s for c, v in per_cat.items() if not c.startswith("lang:") for s in v]
    out["ALL"] = {"hit": sum(h for h, _ in allv) / len(allv), "n": len(allv)}
    out["lat_ms_p50"] = sorted(lat)[len(lat) // 2]
    out["lat_ms_max"] = max(lat)
    if verbose:
        for m in misses:
            print("     miss", m)
    return out


def main():
    collection = sys.argv[1] if len(sys.argv) > 1 else "docintel"
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    modes = [a for a in sys.argv[3:] if not a.startswith("-")] or ["bm25", "dense", "hybrid", "graph"]
    kw = {}
    qfile = Path(__file__).parent / "questions.json"
    for a in sys.argv[3:]:
        if a.startswith("--alts="):              # {question id: [translations]} sent as altQueries
            ALTS.update(json.load(open(a.split("=", 1)[1], encoding="utf-8")))
            continue
        if a.startswith("--questions="):
            qfile = Path(a.split("=", 1)[1])
            continue
        if a.startswith("--") and "=" in a:          # e.g. --fusion=rrf --max_per_doc=0 --w_graph=0.5
            k_, v = a[2:].split("=", 1)
            kw[k_] = float(v) if v.replace(".", "", 1).isdigit() and "." in v else int(v) if v.isdigit() else v
    QS.extend(json.loads(qfile.read_text(encoding="utf-8")))
    eng = default_engine(os.environ.get("RAG_DATA_DIR", "data"))
    eng.query("bench", collection, "warm up", QueryOptions(top_k=1))
    print(f"questions={qfile.name} ({len(QS)})  k={k}  (docset questions use k=10, score = doc recall)")
    cats = list(dict.fromkeys(q["cat"] for q in QS))
    cats = [c for c in ("lookup", "semantic", "multihop", "crosslingual") if c in cats] + \
           [c for c in cats if c not in ("lookup", "semantic", "multihop", "crosslingual", "docset")]
    langs = sorted({"lang:" + q["lang"] for q in QS if "lang" in q})
    print(f"{'mode':8s} " + " ".join(f"{c[:12]:>12s}" for c in cats) + f" {'docset':>7s} {'ALL':>5s} "
          + " ".join(f"{c[5:]:>10s}" for c in langs) + f" {'p50ms':>6s}")
    for mode in modes:
        t = time.time()
        r = run(eng, collection, k, mode, verbose="-v" in sys.argv, **kw)
        cell = lambda c: f"{r[c]['hit']:.2f}/{r[c]['mrr']:.2f}" if c in r else "-"  # noqa: E731
        print(f"{mode:8s} " + " ".join(f"{cell(c):>12s}" for c in cats)
              + f" {r['docset']['hit'] if 'docset' in r else float('nan'):7.2f} {r['ALL']['hit']:5.2f} "
              + " ".join(f"{cell(c):>10s}" for c in langs)
              + f" {r['lat_ms_p50']:6.0f}   ({time.time() - t:.1f}s)")
    m = psutil.Process().memory_info()
    print(f"memory: rss={m.rss / 2**20:.0f}MB peak={getattr(m, 'peak_wset', 0) / 2**20:.0f}MB")


if __name__ == "__main__":
    main()
