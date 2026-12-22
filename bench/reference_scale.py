"""Index installed .NET reference XML and test exact symbol and excerpt retrieval."""
import argparse
import hashlib
import json
import random
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.benchmark import memory, percentiles
from rag2g.chunking import Chunk
from rag2g.engine import QueryOptions, default_engine


def build(col, files, samples):
    rng = random.Random(236)
    digest = hashlib.sha256()
    cases = []
    seen = set()
    eligible = 0
    for path in files:
        raw = path.read_bytes()
        digest.update(hashlib.sha256(raw).digest())
        chunks = []
        for node in ET.fromstring(raw).iter("member"):
            key = node.get("name")
            if not key or key in seen:
                continue
            seen.add(key)
            body = " ".join(" ".join(node.itertext()).split())
            if not body:
                continue
            chunks.append(Chunk(len(chunks), key, body, "text", None, None))
            summary = node.find("summary")
            words = re.findall(r"[a-zA-Z]{3,}", " ".join(summary.itertext())) if summary is not None else []
            if len(words) < 8:
                continue
            eligible += 1
            item = (key, key[2:].partition("(")[0], " ".join(words[:8]))
            pos = rng.randrange(eligible)
            if len(cases) < samples:
                cases.append(item)
            elif pos < samples:
                cases[pos] = item
        if chunks:
            col.add_document(str(path.relative_to(path.parents[4])), path.name, hashlib.sha256(raw).hexdigest(),
                             0, 0, chunks, None, [{}] * len(chunks))
    if len(cases) != samples:
        raise ValueError("insufficient reference material")
    return digest.hexdigest(), cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packs", type=Path)
    parser.add_argument("--version", default="8.0.17")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.packs.glob(f"*.Ref/{args.version}/ref/net*/*.xml"))
    if args.output.exists() or not files or args.samples < 1:
        parser.error("provide reference files, positive samples and an unused output path")
    with tempfile.TemporaryDirectory() as tmp:
        engine = default_engine(tmp, lexical_only=True)
        try:
            start = time.perf_counter()
            col = engine.collection("test", "docs")
            digest, cases = build(col, files, args.samples)
            report = dict(index_s=time.perf_counter() - start, index=col.stats(), fixture=digest,
                          version=args.version, files=len(files), queries_per_task=len(cases))
            print(report, flush=True)
            for adaptive in (False, True):
                opts = QueryOptions(mode="bm25", adaptive=adaptive)
                engine.query("test", "docs", "enumerable", opts)
                for num, task in enumerate(("symbol", "excerpt"), 1):
                    timings, ranks = [], []
                    for case in cases:
                        start = time.perf_counter()
                        result = engine.query("test", "docs", case[num], opts)
                        timings.append(1000 * (time.perf_counter() - start))
                        ranks.append(next((c["rank"] for c in result["chunks"] if c["section"] == case[0]), 0))
                    report[task + ("_adaptive" if adaptive else "")] = dict(
                        top1=ranks.count(1), hits=len(cases)-ranks.count(0), ms=percentiles(timings))
            report["memory"] = memory()
            with args.output.open("x", encoding="utf8") as f:
                json.dump(report, f, indent=2)
        finally:
            engine.close()


if __name__ == "__main__":
    main()
