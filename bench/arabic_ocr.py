"""Measure Arabic token edit distance on rendered PDF pages and optional notice amounts."""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag2g import ocr

AMOUNTS = {
    "AOO-41": ["3 000,00", "180 000,00", "360 000,00"],
    "BKAM-50": ["26 000,00", "2 370 000,00", "5 760 000,00"],
    "MAECAMRE-05": ["6 760 800.00", "100 000.00"],
    "TGR-12": ["1.519.200,00", "20000"],
}


def words(s):
    clean = unicodedata.normalize("NFKC", s).replace("\u0640", "")
    return re.findall(r"[\u0621-\u063a\u0641-\u064a]+", clean)


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, word in enumerate(a, 1):
        row = [i]
        for j, other in enumerate(b, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j-1] + (word != other)))
        previous = row
    return previous[-1]


def evaluate(read, notices=None):
    import pymupdf
    pages = {}
    for pdf in sorted((ROOT / "bench").glob("*/ar*.pdf")):
        with pymupdf.open(pdf) as doc:
            page = doc[0]
            ref = words(page.get_text())
            hyp = words(read(pdf.name, page))
            pages[pdf.name] = dict(reference=len(ref), errors=distance(ref, hyp))
    total = sum(p["reference"] for p in pages.values())
    errors = sum(p["errors"] for p in pages.values())
    result = dict(pages=pages, reference=total, errors=errors, arabic_wer=errors / total)
    if notices:
        checks = {}
        for key, amounts in AMOUNTS.items():
            pdf, = [p for p in notices.glob(key + "*.pdf") if "avis" in p.name.lower()
                    and "ar" in p.name.lower() and "fran" not in p.name.lower()]
            with pymupdf.open(pdf) as doc:
                text = " ".join(read(key, doc[0]).replace("\u200e", "").replace("\u200f", "").split())
            checks[key] = {v: bool(re.search(r"(?<!\d)" + re.escape(v) + r"(?!\d)", text)) for v in amounts}
        result["amounts"] = checks
    return result


def recognize(name, page):
    import pymupdf
    if not ocr.available():
        raise RuntimeError("Tesseract or the configured container runtime is missing")
    png = page.get_pixmap(dpi=ocr.dpi(), colorspace=pymupdf.csGRAY).tobytes("png")
    return ocr.ocr_png(png)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notices", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(recognize, args.notices), indent=2))
