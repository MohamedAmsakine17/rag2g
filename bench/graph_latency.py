"""Measure graph retrieval on an existing index without a result cache."""
import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag2g.engine import QueryOptions, default_engine
from bench.compare.score import score


def peak_mib():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("--mode", choices=("graph", "lexical_graph"), default="lexical_graph")
    parser.add_argument("--tenant", default="bench")
    parser.add_argument("--collection", default="shared")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--questions", type=Path, default=Path(__file__).with_name("questions_c6_test.json"))
    args = parser.parse_args()
    questions = json.loads(args.questions.read_text(encoding="utf8"))
    if args.passes < 1 or not questions:
        parser.error("at least one pass and question required")
    os.environ["RAG_QUERY_CACHE_KB"] = "0"
    start = time.perf_counter()
    engine = default_engine(args.index, lexical_only=args.mode == "lexical_graph")
    try:
        col = engine.collection(args.tenant, args.collection, create=False)
        if col is None:
            parser.error("collection missing")
        engine.check_graph_budget(col)
        col.graph()
        opts = QueryOptions(mode=args.mode, adaptive=True)
        report = dict(machine=platform.machine(), mode=args.mode, questions=len(questions),
                      setup_ms=round(1000 * (time.perf_counter() - start), 2), passes=[])
        for _ in range(args.passes):
            timings, cpu, hits, anchors = [], 0, 0, 0
            for q in questions:
                cpu_start, t = time.process_time(), time.perf_counter()
                result = engine.query(args.tenant, args.collection, q["q"], opts)
                timings.append(1000 * (time.perf_counter() - t))
                cpu += time.process_time() - cpu_start
                if result.get("error") or result.get("cache_hit"):
                    raise RuntimeError("invalid query measurement")
                chunks = result["chunks"]
                raw = col.get_chunks([c["chunk_id"] for c in chunks])
                def matched(original):
                    return score(q, [{"doc_key": c["doc_key"].split("_")[0],
                                      "text": c["section"] + "\n" +
                                      (raw[c["chunk_id"]].text if original else c["text"])}
                                     for c in chunks])[0]
                hits += matched(False)
                anchors += matched(True)
            report["passes"].append(dict(first_ms=round(timings[0], 2),
                median_ms=round(statistics.median(timings), 2),
                p95_ms=round(sorted(timings)[math.ceil(len(timings)*.95)-1], 2),
                mean_cpu_ms=round(cpu * 1000 / len(timings), 2),
                anchor_hits=anchors, passage_hits=hits))
        report["peak_mib"] = round(peak_mib(), 1)
        report["encoder_loaded"] = engine.embedder is not None
        print(json.dumps(report, indent=2))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
