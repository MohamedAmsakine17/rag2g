"""Offline smoke test. Run in a fresh process for each mode and record the platform."""
import argparse
import json
import platform
import sqlite3
import sys
import tempfile
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lexical-only", action="store_true")
    parser.add_argument("--require-arm64", action="store_true")
    args = parser.parse_args()
    arch = platform.machine().lower()
    if args.require_arm64 and (platform.system() != "Linux" or arch not in ("arm64", "aarch64")):
        parser.error("requires a Linux ARM64 process")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    start = time.perf_counter()
    from rag2g.engine import default_engine
    from rag2g.paths import models_dir
    if not args.lexical_only and not (models_dir() / "granite-97m-r2" / "model_quint8_avx2.onnx").exists():
        parser.error("provision the default Granite 97M model before the offline test")
    with tempfile.TemporaryDirectory() as tmp:
        engine = default_engine(tmp, lexical_only=args.lexical_only)
        try:
            loaded = time.perf_counter()
            source = "# Gateway\nGateway port 8080.\n# Service\nLe service est actif. الخدمة متاحة."
            first = engine.ingest("test", "edge", "spec.md", source.encode(), ocr=False)
            assert first.status == "indexed" and first.chunks == 2, first
            result = engine.query("test", "edge", "Gateway 8080")
            assert "8080" in result["context"], result
            edited = engine.ingest("test", "edge", "spec.md", source.replace("8080", "9090").encode(), ocr=False)
            assert edited.status == "indexed", edited
            assert (edited.embedded_chunks, edited.reused_chunks) == ((0, 0) if args.lexical_only else (1, 1))
            result = engine.query("test", "edge", "Gateway 9090")
            assert "9090" in result["context"] and "8080" not in result["context"]
            assert engine.collection("test", "edge").delete_document("spec.md")
            assert not engine.query("test", "edge", "Gateway")["chunks"]
            if args.lexical_only:
                assert not {"numpy", "onnxruntime", "tokenizers", "sqlite_vec", "scipy"} & sys.modules.keys()
            peak = Path("/sys/fs/cgroup/memory.peak")
            print(json.dumps(dict(arch=arch, os=platform.system(), python=platform.python_version(),
                                  sqlite=sqlite3.sqlite_version, mode=result["mode"],
                                  load_s=round(loaded - start, 3), query_ms=result["took_ms"],
                                  embedded=edited.embedded_chunks, reused=edited.reused_chunks,
                                  cgroup_peak_bytes=int(peak.read_text()) if peak.exists() else None)))
        finally:
            engine.close()


if __name__ == "__main__":
    main()
