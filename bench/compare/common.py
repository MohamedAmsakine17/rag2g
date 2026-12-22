"""Shared by the benchmark runners (each runs in its own process and its own venv).

A runner indexes a corpus folder, asks every question once (top 5, no translations, no
tuning), and writes results/<system>.json:
  {"system", "setup", "files", "index_s", "load_s", "peak_wset_mb", "peak_commit_mb",
   "queries": [{"id", "ms", "hits": [{"doc_key", "text"}]}]}
Scoring is done by score.py, the same for every system.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

import psutil

K = 5

# be gentle with the machine: below-normal priority (threads are capped by the caller with
# OMP_NUM_THREADS / RAG_THREADS so every system gets the same CPU budget)
if platform.system() == "Windows":
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
else:
    os.nice(5)


def doc_key(path: str) -> str:
    """Document key = file-name prefix before the first underscore (fr01_xxx.pdf -> fr01)."""
    return Path(path).name.split("_", 1)[0]


def memory() -> dict:
    m = psutil.Process().memory_info()
    out = {"rss_mb": round(m.rss / 2**20)}
    if platform.system() == "Windows":           # peak working set and peak committed memory
        out["peak_wset_mb"] = round(m.peak_wset / 2**20)
        out["peak_commit_mb"] = round(m.peak_pagefile / 2**20)
    else:
        import resource
        out["peak_wset_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    return out


def run(system: str, setup: str, corpus: Path, questions: Path, out_dir: Path, index_fn, search_fn,
        t_start: float, *, file_names=None) -> None:
    """index_fn(files) -> None; search_fn(question) -> [(path_or_doc_key, text)] best first."""
    files = sorted(p for p in corpus.iterdir() if p.is_file()) if file_names is None else file_names
    qs = json.loads(questions.read_text(encoding="utf-8"))
    t0 = time.time()
    index_fn(files)
    index_s = time.time() - t0
    mem_index = memory()
    out = []
    for q in qs:
        t = time.time()
        hits = search_fn(q["q"])[:K]
        out.append({"id": q["id"], "ms": round((time.time() - t) * 1000, 1),
                    "hits": [{"doc_key": doc_key(p), "text": txt} for p, txt in hits]})
    res = {"system": system, "setup": setup, "files": len(files), "questions": len(qs),
           "load_s": round(t0 - t_start, 1), "index_s": round(index_s, 1), "after_index": mem_index,
           **memory(), "cpus": os.cpu_count(), "python": sys.version.split()[0], "queries": out}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{system}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{system}: indexed {len(files)} files in {index_s:.1f}s, {len(qs)} queries, "
          f"peak working set {res.get('peak_wset_mb')} MB, peak commit {res.get('peak_commit_mb')} MB")
