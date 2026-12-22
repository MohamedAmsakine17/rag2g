"""Paired retrieval quality check for C3–C6. No timing claims or model downloads."""
import argparse
import json
import os
import statistics
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH.parent))

from bench.compare.score import score


def evaluate(engine, name, questions, mode, boost, adaptive=False, verify=False, export=None):
    from rag2g.engine import QueryOptions
    opts = QueryOptions(mode=mode, answer_boost=0 if adaptive or verify else boost,
                        adaptive=adaptive and (verify or bool(boost)), verify=verify and bool(boost))
    scores = {}
    for q in questions:
        result = engine.query("bench", name, q["q"], opts)
        if result.get("error"):
            raise RuntimeError(result["error"])
        passages = [{"doc_key": c["doc_key"].split("_")[0], "text": c["section"] + "\n" + c["text"]}
                    for c in result["chunks"]]
        scores[q["id"]] = (*score(q, passages), bool(passages))
        if export is not None and passages:
            export.append(dict(corpus=name, mode=mode, verify=opts.verify,
                               signals=result["chunks"][0]["signals"], hit=scores[q["id"]][1] == 1))
    return scores


def compare(engine, number, adaptive=False, verify=False, export=None):
    name = f"c{number}"
    fixture = BENCH / f"questions_{name}_test.json"
    all_rows = json.loads(fixture.read_text(encoding="utf8"))
    questions = [q for q in all_rows if q.get("expect")]
    if not questions or len({q["id"] for q in questions}) != len(questions):
        raise ValueError(f"Missing or duplicate evidence questions in {name}")
    empty = []
    for path in sorted((BENCH / f"corpus{number}").iterdir()):
        r = engine.ingest("bench", name, path.name, path, ocr=False)
        if r.status == "empty" and r.pages_without_text:
            empty.append(path.name)
        elif r.status != "indexed" or r.skipped:
            raise RuntimeError(r)
    report = dict(questions=len(questions), excluded=len(all_rows) - len(questions), empty=empty,
                  option="verify" if verify else ("adaptive" if adaptive else "answer_boost"),
                  adaptive_baseline=verify and adaptive)
    for mode in ("graph", "hybrid"):
        before, after = [evaluate(engine, name, questions, mode, b, adaptive, verify, export) for b in (0, 1)]
        report[mode] = dict(
            hits=[sum(h for h, _, _ in rows.values()) for rows in (before, after)],
            top1=[sum(rr == 1 for _, rr, _ in rows.values()) for rows in (before, after)],
            returned=[sum(ok for _, _, ok in rows.values()) for rows in (before, after)],
            mrr5=[statistics.mean(rr for _, rr, _ in rows.values()) for rows in (before, after)],
            gained=[k for k in before if before[k][0] < after[k][0]],
            lost=[k for k in before if before[k][0] > after[k][0]],
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptive", action="store_true", help="compare adaptive ranking with the baseline")
    parser.add_argument("--verify", action="store_true", help="compare evidence checks off/on at the chosen ranking")
    parser.add_argument("--export", type=Path, help="write top passage calibration labels")
    args = parser.parse_args()
    if args.export and not (args.adaptive and args.verify):
        parser.error("--export requires --adaptive --verify")
    labels = [] if args.export else None
    os.environ.update(RAG_THREADS="2", RAG_EMBED_PARALLEL="2", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", RAG_SPACY_MODEL="", RAG_EMBED_MODEL="granite-97m-r2",
                      RAG_EMBED_MAX_TOKENS="512")
    from rag2g.engine import default_engine
    from rag2g.paths import models_dir
    model = models_dir() / "granite-97m-r2"
    if not all((model / f).is_file() for f in ("tokenizer.json", "model_quint8_avx2.onnx")):
        raise FileNotFoundError("Provision Granite with python -m rag2g download-model")
    with tempfile.TemporaryDirectory() as folder:
        engine = default_engine(Path(folder), lexical_only=False)
        try:
            # Reuse the same query vector for each pair. Never use this cache for latency runs.
            engine.embedder.embed_query = lru_cache(maxsize=128)(engine.embedder.embed_query)
            report = {}
            for number in range(3, 7):
                print(f"Indexing and comparing C{number}", file=sys.stderr, flush=True)
                report[f"c{number}"] = compare(engine, number, args.adaptive, args.verify, labels)
                engine.drop_collection("bench", f"c{number}")
            print(json.dumps(report, indent=2))
            if args.export:
                args.export.write_text(json.dumps(dict(fingerprint=engine.embedder.fingerprint, rows=labels)),
                                       encoding="utf8")
        finally:
            engine.close()


if __name__ == "__main__":
    main()
