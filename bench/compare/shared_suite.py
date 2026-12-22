"""Run the C6 shared-passage comparison serially under Windows process limits."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
QUESTIONS = BENCH / "questions_c6_test.json"
SYSTEMS = ("rag2g_dense", "llamaindex", "qdrant", "chroma", "langchain_faiss",
           "rag2g_bm25", "haystack_bm25", "langchain_hybrid", "haystack_hybrid",
           "rag2g_hybrid", "rag2g_graph", "rag2g_lexical_graph")


def validate(folder, output, systems, questions=QUESTIONS):
    ids = [q["id"] for q in json.loads(questions.read_text(encoding="utf8"))]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate question IDs")
    with (folder / "shared.jsonl").open(encoding="utf8") as fp:
        passages = {(r["file"].split("_")[0], r["text"]) for r in map(json.loads, fp)}
    for name in systems:
        data = json.loads((output / (name + ".json")).read_text(encoding="utf8"))
        if data["system"] != name or [q["id"] for q in data["queries"]] != ids:
            raise ValueError("Unexpected system or missing questions in " + name)
        for item in data["queries"]:
            if len(item["hits"]) > 5 or any((h["doc_key"], h["text"]) not in passages
                                             for h in item["hits"]):
                raise ValueError(f"Invalid source passage in {name} {item['id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("other_python", type=Path)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--corpus", type=Path, default=BENCH / "corpus6")
    parser.add_argument("work", type=Path, help="New directory for the index and results")
    parser.add_argument("--reuse-index", action="store_true", help="Reuse the existing shared export")
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    args = parser.parse_args()
    folder, output = args.work / "index", args.work / "results"
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4", RAG_THREADS="2",
                      RAG_EMBED_PARALLEL="2", RAG_LEXICAL_ONLY="0")
    if not args.reuse_index:
        subprocess.run([sys.executable, HERE / "prepare_shared.py", args.corpus, folder], check=True)
    failures = []
    for system in args.systems:
        python = sys.executable if system.startswith("rag2g_") else args.other_python
        cmd = [python, "-B", HERE / "run_shared.py", system, folder, args.questions, output]
        if os.name == "nt":
            cmd = [sys.executable, BENCH / "run_capped.py", "2048", "--", *cmd]
        if subprocess.run(cmd).returncode:
            failures.append(system)
    if failures:
        raise SystemExit("Failed runs: " + ", ".join(failures))
    validate(folder, output, args.systems, args.questions)
    subprocess.run([sys.executable, HERE / "score.py", args.questions, output], check=True)


if __name__ == "__main__":
    main()
