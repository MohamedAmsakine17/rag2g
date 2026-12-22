"""Offline benchmark. Run python bench/benchmark.py --help from a source checkout."""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(ROOT))
from bench.compare.score import score

clock = time.perf_counter
PROFILES = ("lexical", "full", "scale")


def percentiles(values):
    cut = statistics.quantiles(values, n=100, method="inclusive")
    return {f"p{p}": round(cut[p - 1], 3) for p in (50, 95, 99)}


def digest(files):
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.relative_to(ROOT).as_posix().encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def memory():
    import psutil
    info = psutil.Process().memory_info()
    if os.name == "nt":
        peak = info.peak_wset
    else:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
    group = Path("/sys/fs/cgroup/memory.peak")
    return dict(rss_bytes=info.rss, process_peak_bytes=peak,
                cgroup_peak_bytes=int(group.read_text()) if group.is_file() else None)


def scale_index(col, questions, n, dim):
    """Timing fixture only. Skip inference, parsing and extraction at index time."""
    import numpy as np
    from rag2g.chunking import Chunk
    rng = np.random.default_rng(7)
    for offset in range(0, n, 500):
        count = min(500, n - offset)
        rows = [Chunk(i, "Maintenance", questions[(offset + i) % len(questions)]["q"]
                      + f" Ticket REF-{offset+i}", "text", 1, 1) for i in range(count)]
        vectors = rng.integers(-127, 128, (count, dim), dtype=np.int8)
        col.add_document(str(offset), "test.txt", str(offset), 1, 0, rows, vectors, [{}] * count)


def updates(engine):
    """Edit one independent section and compare with forced full recomputation."""
    raw = "".join(f"# Section {i}\nGateway number {i} uses port {8000+i}.\n" for i in range(64)).encode()
    edited = raw.replace(b"port 8020.", b"port 9020.")
    records = {}
    for label, content in (("new", raw), ("unchanged", raw), ("edit", edited), ("forced", edited)):
        start = clock()
        r = engine.ingest("bench", "updates", "ports.md", content, ocr=False, force=label == "forced")
        if r.status != ("unchanged" if label == "unchanged" else "indexed") or r.chunks != 64:
            raise RuntimeError(r)
        records[label] = dict(ms=round((clock() - start) * 1000, 3),
                              embedded=r.embedded_chunks, reused=r.reused_chunks)
        if label == "edit":
            if (r.embedded_chunks, r.reused_chunks) != (1, 63):
                raise RuntimeError("unexpected embedding reuse")
            from rag2g.engine import QueryOptions
            for port, expected in (("9020", True), ("8020", False)):
                result = engine.query("bench", "updates", port, QueryOptions(mode="bm25"))
                if (port in result["context"]) != expected:
                    raise RuntimeError("incorrect evidence after update")
    return records


def retrieve(engine, questions, modes, repeats, synthetic, answer_boost, adaptive=False):
    from rag2g.engine import QueryOptions
    samples = {m: [] for m in modes}
    for mode in modes:
        engine.query("bench", "c6", "maintenance", QueryOptions(mode=mode, answer_boost=answer_boost, adaptive=adaptive))
    for i in range(repeats):
        order = list(questions)
        random.Random(17 + i).shuffle(order)
        for mode in modes[i % len(modes):] + modes[:i % len(modes)]:
            opts = QueryOptions(mode=mode, answer_boost=answer_boost, adaptive=adaptive)
            for q in order:
                start = clock()
                result = engine.query("bench", "c6", q["q"], opts)
                elapsed = (clock() - start) * 1000
                if result.get("error"):
                    raise RuntimeError(result["error"])
                hits = result["chunks"]
                row = dict(id=q["id"], repeat=i, ms=round(elapsed, 4),
                           chunks=[c["chunk_id"] for c in hits])
                if not synthetic:
                    row["hit"], row["rr"] = score(q, [
                        {"doc_key": c["doc_key"].split("_")[0], "text": c["section"] + "\n" + c["text"]}
                        for c in hits])
                samples[mode].append(row)
    summary = {}
    for mode, rows in samples.items():
        stats = dict(samples=len(rows), latency_ms=percentiles([r["ms"] for r in rows]))
        if not synthetic:
            first = {r["id"]: r for r in rows if r["repeat"] == 0}
            stats.update(hits=sum(r["hit"] for r in first.values()), questions=len(first),
                         mrr5=statistics.mean(r["rr"] for r in first.values()),
                         changed_rankings=sum(r["chunks"] != first[r["id"]]["chunks"] for r in rows))
            for field in ("lang", "cat"):
                stats[field] = {label: sum(first[q["id"]]["hit"] for q in questions if q[field] == label)
                                for label in sorted({q[field] for q in questions})}
        summary[mode] = stats
        print(mode, stats, flush=True)
    return summary, samples


def document_scores(engine, questions, modes, answer_boost, adaptive=False):
    from rag2g.engine import QueryOptions
    def dcg(gains):
        return sum(g / math.log2(i + 2) for i, g in enumerate(gains))

    scores = {}
    for mode in modes:
        opts = QueryOptions(mode=mode, top_k=10, max_per_doc=1, max_context_chars=100000,
                            answer_boost=answer_boost, adaptive=adaptive)
        rows = []
        for q in questions:
            result = engine.query("bench", "c6", q["q"], opts)
            docs = [c["doc_key"].split("_")[0] for c in result["chunks"]]
            if result.get("error") or len(set(docs)) != len(docs):
                raise RuntimeError(f"invalid document ranking for {mode} {q['id']}")
            gold = set(q["docs"])
            correct = len(set(docs[:5]) & gold)
            rows.append((correct / len(gold), correct / 5,
                         dcg([d in gold for d in docs]) / dcg([1] * min(10, len(gold)))))
        scores[mode] = dict(zip(("recall5", "precision5", "ndcg10"), map(statistics.mean, zip(*rows))))
    return scores


def run(args, root):
    lexical, synthetic = args.profile == "lexical", args.profile == "scale"
    os.environ.update(RAG_THREADS=str(args.threads), RAG_EMBED_PARALLEL=str(args.parallel),
                      RAYON_NUM_THREADS=str(args.parallel), OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", RAG_SPACY_MODEL="", RAG_OCR="off", RAG_EMBED_MODEL="granite-97m-r2",
                      RAG_EMBED_MAX_TOKENS="512")
    files = sorted(f for f in (BENCH / "corpus6").iterdir() if f.is_file())
    qfile = BENCH / "questions_c6_test.json"
    questions = json.loads(qfile.read_text(encoding="utf8"))
    if len(files) != 25 or len(questions) != 60 or len({q["id"] for q in questions}) != 60:
        raise ValueError("expected complete C6 corpus and 60 unique questions")
    if args.snapshot:
        target = root / "bench/c6/index.sqlite"
        target.parent.mkdir(parents=True)
        shutil.copyfile(args.snapshot, target)
    start = clock()
    from rag2g.engine import default_engine, ResourceLimits
    from rag2g.paths import models_dir
    if not lexical:
        folder = models_dir() / "granite-97m-r2"
        if not (folder / "tokenizer.json").is_file() or not (folder / "model_quint8_avx2.onnx").is_file():
            raise FileNotFoundError("provision Granite 97M first with python -m rag2g download-model")
    engine = default_engine(root, lexical_only=lexical, limits=ResourceLimits())
    try:
        report = dict(profile=args.profile, repeats=args.repeats, threads=args.threads, parallel=args.parallel,
                      load_s=clock() - start, after_load=memory(), platform=platform.platform(),
                      arch=platform.machine(), python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                      model=getattr(engine.embedder, "name", None), fingerprint=getattr(engine.embedder, "fingerprint", None),
                      limits=asdict(engine.limits), source_hash=digest([*ROOT.glob("rag2g/*.py"),
                          ROOT / "rag2g/data/org_lexicon.tsv", Path(__file__).resolve(), BENCH / "compare/score.py"]),
                      fixture_hash=digest(files + [qfile]), snapshot=bool(args.snapshot))
        report["packages"] = {p: version(p) for p in ("psutil", "snowballstemmer", "pymupdf", "python-docx",
                              "openpyxl", "python-pptx", "numpy", "scipy", "sqlite-vec", "onnxruntime", "tokenizers")}
        start = clock()
        col = engine.collection("bench", "c6")
        if args.snapshot:
            actual = {r["doc_key"]: col.find_document(r["doc_key"])["sha256"] for r in col.documents()}
            if actual != {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}:
                raise ValueError("snapshot does not match C6")
        elif synthetic:
            scale_index(col, questions, args.chunks, engine.embedder.dim)
        else:
            for f in files:
                r = engine.ingest("bench", "c6", f.name, f, ocr=False)
                if r.status != "indexed" or r.skipped:
                    raise RuntimeError(r)
        report["index_s"] = None if args.snapshot else clock() - start
        if args.profile == "full":
            start = clock()
            col.graph()
            report["graph_s"] = clock() - start
        report["index"] = col.stats()
        if synthetic and report["index"]["chunks"] != args.chunks:
            raise RuntimeError("incomplete scale index")
        print(args.profile, report["index"], flush=True)
        modes = ["bm25"] if lexical else ["bm25", "dense", "hybrid"]
        if args.profile == "full":
            modes.append("graph")
        report["answer_boost"] = args.answer_boost
        report["adaptive"] = args.adaptive
        report["summary"], report["queries"] = retrieve(
            engine, questions, modes, args.repeats, synthetic, args.answer_boost, args.adaptive)
        report["after_retrieval"] = memory()
        if not synthetic:
            report["documents"] = document_scores(engine, questions, modes, args.answer_boost, args.adaptive)
        if args.profile == "full" and not args.snapshot:
            report["updates"] = updates(engine)
        report["final"] = memory()
        return report
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=(*PROFILES, "all"), default="all")
    parser.add_argument("--output", type=Path, required=True, help="directory for new JSON reports")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--answer-boost", type=float, default=0.0, help="hybrid and graph answer type bonus (0 to 1)")
    parser.add_argument("--adaptive", action="store_true", help="use bounded adaptive reranking")
    parser.add_argument("--chunks", type=int, default=100000, help="synthetic scale rows")
    parser.add_argument("--snapshot", type=Path, help="trusted closed C6 index.sqlite for full query-only replay")
    args = parser.parse_args()
    if not 0 <= args.answer_boost <= 1:
        parser.error("answer boost must be between 0 and 1")
    if min(args.repeats, args.chunks, args.threads, args.parallel) < 1:
        parser.error("counts must be positive")
    if args.snapshot and args.profile != "full":
        parser.error("--snapshot requires --profile full")
    args.output.mkdir(parents=True, exist_ok=True)
    selected = PROFILES if args.profile == "all" else [args.profile]
    if any((args.output / f"{name}.json").exists() for name in selected):
        parser.error("report exists, choose another output directory")
    if args.profile == "all":
        for name in selected:
            subprocess.run([sys.executable, "-B", __file__, "--profile", name, "--output", str(args.output),
                            "--repeats", str(args.repeats), "--chunks", str(args.chunks),
                            "--threads", str(args.threads), "--parallel", str(args.parallel),
                            "--answer-boost", str(args.answer_boost), *(["--adaptive"] if args.adaptive else [])],
                           check=True)
        return
    with tempfile.TemporaryDirectory(prefix="rag2g-benchmark-") as root:
        result = run(args, Path(root))
    with (args.output / f"{args.profile}.json").open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
