"""Optional OCR for scanned PDF pages and images, with Tesseract (Arabic + French + English).

Tesseract runs as a separate process, one page at a time: its memory (~100-250 MB per page)
is never added to the service's, and a crash or timeout loses one page, not the service.
It is used when the `tesseract` binary is found (Docker image: installed with ara/fra/eng)
and RAG_OCR is not "off". Without it, scanned pages are reported in `pages_without_text`
so the caller can OCR them upstream (e.g. with olmOCR) and send the text instead.

  RAG_OCR=off            disable
  RAG_OCR_LANGS          default "ara+fra+eng" (only the installed ones are used)
  RAG_TESSERACT          path to the binary (default: found on PATH)
  RAG_OCR_DPI            render resolution, default 300
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from functools import lru_cache

_BLANKS = re.compile(r"\n\s*\n")


@lru_cache(maxsize=1)
def _binary() -> str | None:
    if os.environ.get("RAG_OCR", "").lower() in ("off", "0", "false", "no"):
        return None
    return shutil.which(os.environ.get("RAG_TESSERACT", "tesseract"))


@lru_cache(maxsize=1)
def _langs() -> str:
    want = os.environ.get("RAG_OCR_LANGS", "ara+fra+eng").split("+")
    try:
        out = subprocess.run([_binary(), "--list-langs"], capture_output=True, text=True, timeout=30).stdout
        have = {ln.strip() for ln in out.splitlines()[1:]}
    except (OSError, subprocess.SubprocessError):
        have = set()
    use = [lg for lg in want if lg in have] or ["eng"]
    return "+".join(use)


def available() -> bool:
    return _binary() is not None


def dpi() -> int:
    return int(os.environ.get("RAG_OCR_DPI", "300"))


def ocr_png(png: bytes, timeout: int = 180) -> str:
    """Text of one page image (PNG bytes); '' on failure."""
    exe = _binary()
    if not exe:
        return ""
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}      # one core per page, bounded memory
    try:
        r = subprocess.run([exe, "stdin", "stdout", "-l", _langs(), "--psm", "3"], input=png,
                           capture_output=True, timeout=timeout, env=env)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.decode("utf-8", "replace") if r.returncode == 0 else ""


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in _BLANKS.split(text) if p.strip()]
