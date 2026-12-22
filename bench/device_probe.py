"""Offline lexical retrieval probe with similar device names and revised service records."""
import argparse
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-arm64", action="store_true")
    args = parser.parse_args()
    if args.require_arm64 and platform.machine().lower() not in ("arm64", "aarch64"):
        parser.error("ARM64 required")
    from rag2g.engine import QueryOptions, ResourceLimits, default_engine
    from bench.benchmark import memory, percentiles

    with tempfile.TemporaryDirectory() as folder:
        limits = ResourceLimits(max_candidates=64, max_rerank_chunks=24, max_context_chars=1200)
        engine = default_engine(folder, lexical_only=True, limits=limits)
        try:
            def put(device, interval):
                text = f"Module {device}. Inspection interval: {interval} hours."
                result = engine.ingest("test", "manuals", f"{device} - service.txt", text.encode())
                if result.status != "indexed":
                    raise RuntimeError(result)

            devices = {f"AX-{i}": i + 300 for i in range(100, 200)}
            for device, interval in devices.items():
                put(device, interval)
            report = {"arch": platform.machine(), "devices": len(devices)}

            def search(device, adaptive=True, verify=False):
                opts = QueryOptions(mode="bm25", adaptive=adaptive, verify=verify, top_k=3)
                return engine.query("test", "manuals", f"What is the inspection interval for {device}?", opts)

            for label, adaptive, verify in (("baseline", False, False), ("adaptive", True, False),
                                            ("checked", True, True)):
                search("AX-100", adaptive, verify)
                times, hits = [], 0
                for device, interval in devices.items():
                    start = time.perf_counter()
                    result = search(device, adaptive, verify)
                    times.append((time.perf_counter() - start) * 1000)
                    first = result["chunks"][0]
                    hits += (first["doc_key"] == f"{device} - service.txt" and
                             f"{interval} hours" in first["text"])
                report[label] = {"top1": hits, "ms": percentiles(times)}
            put("AX-142", 900)
            result = search("AX-142", verify=True)
            if "900 hours" not in result["chunks"][0]["text"] or "442 hours" in result["context"]:
                raise RuntimeError("revision check failed")
            for device in ("AX-1420", "AX-999"):
                missing = search(device, verify=True)
                if missing["chunks"] or missing["context"] or missing["verification"]["decision"] != "abstain":
                    raise RuntimeError("unverified device surfaced")
            engine.ingest("test", "manuals", "alternate.txt", b"Module AX-142. Inspection interval: 442 hours.")
            conflict = search("AX-142", verify=True)
            if conflict["context"] or conflict["verification"]["reason"] != "conflicting_values":
                raise RuntimeError("conflicting intervals not detected")
            report.update(missing_passed=True, conflict_passed=True)
            if {"numpy", "scipy", "onnxruntime", "sqlite_vec"} & sys.modules.keys():
                raise RuntimeError("unexpected vector dependency")
            report.update(revision_passed=True, memory=memory())
            print(json.dumps(report))
        finally:
            engine.close()


if __name__ == "__main__":
    main()
