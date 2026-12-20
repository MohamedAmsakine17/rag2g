"""The first 26-file test corpus, as an application would feed it to the RAG:
fully-native files go through our parsers, scans/photos/hybrids come as OCR output (olmOCR JSON)."""
import os
from pathlib import Path

CORPUS = Path("G:/docintel-bench/corpus")
OCR = Path("G:/docintel-bench/results/olmocr_hybrid")
NATIVE = {"01", "02", "10", "11", "15", "18", "19"}


def corpus_files() -> list[tuple[str, str, Path]]:
    """(doc_key, display name, path)"""
    out = []
    for f in sorted(CORPUS.iterdir()):
        if not f.is_file():
            continue
        fid = f.name[:2]
        if fid in NATIVE:
            out.append((fid, f.name, f))
        elif (OCR / f"{fid}.json").exists():
            out.append((fid, f.stem + ".ocr.json", OCR / f"{fid}.json"))
    return out


ML_CORPUS = Path(__file__).parent / "ml_corpus"


def ml_corpus_files() -> list[tuple[str, str, Path]]:
    """The multilingual (Arabic / English / French / mixed) corpus: doc_key = file prefix (en03)."""
    return [(f.name.split("_", 1)[0], f.name, f) for f in sorted(ML_CORPUS.iterdir()) if f.is_file()]


C3_CORPUS = Path(__file__).parent / "corpus3"
C4_CORPUS = Path(__file__).parent / "corpus4"
C5_CORPUS = Path(__file__).parent / "corpus5"


def c3_corpus_files() -> list[tuple[str, str, Path]]:
    """Sealed corpus 3 (hospital network, FR/EN/AR/mixed), written by an independent agent."""
    return [(f.name.split("_", 1)[0], f.name, f) for f in sorted(C3_CORPUS.iterdir()) if f.is_file()]


def c4_corpus_files() -> list[tuple[str, str, Path]]:
    """Sealed corpus 4 (tramway authority, FR/EN/AR/mixed + 3 scans), by an independent agent."""
    return [(f.name.split("_", 1)[0], f.name, f) for f in sorted(C4_CORPUS.iterdir()) if f.is_file()]


def c5_corpus_files() -> list[tuple[str, str, Path]]:
    """Sealed corpus 5 (hospital building + research grants, multi-hop heavy: 3 contact
    directories), by an independent agent."""
    return [(f.name.split("_", 1)[0], f.name, f) for f in sorted(C5_CORPUS.iterdir()) if f.is_file()]


def files_for(collection: str) -> list[tuple[str, str, Path]]:
    corpus = os.environ.get("RAG_BENCH_CORPUS") or next(
        (c for c in ("ml", "c3", "c4", "c5") if collection.startswith(c)), "docintel")
    return {"ml": ml_corpus_files, "c3": c3_corpus_files, "c4": c4_corpus_files, "c5": c5_corpus_files}.get(corpus, corpus_files)()
