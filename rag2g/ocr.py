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
  RAG_OCR_IMAGE          optional local Docker image containing Tesseract
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from functools import lru_cache

_BLANKS = re.compile(r"\n\s*\n")


@lru_cache(maxsize=1)
def _binary() -> str | None:
    if os.environ.get("RAG_OCR", "").lower() in ("off", "0", "false", "no"):
        return None
    if os.getenv("RAG_OCR_IMAGE"):
        return shutil.which("docker")
    return shutil.which(os.environ.get("RAG_TESSERACT", "tesseract"))


def _command(exe):
    image = os.getenv("RAG_OCR_IMAGE")
    if not image:
        return [exe]
    if not re.fullmatch(r"[a-z0-9][a-zA-Z0-9._/@:-]*", image):
        raise ValueError("invalid OCR image name")
    return [exe, "run", "--rm", "-i", "--pull=never", "--network=none", "--user=1000:1000",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--memory=1g", "--cpus=2",
            "-e", "OMP_THREAD_LIMIT=1", "--entrypoint=tesseract", image]


@lru_cache(maxsize=1)
def _langs() -> str:
    want = os.environ.get("RAG_OCR_LANGS", "ara+fra+eng").split("+")
    try:
        out = subprocess.run([*_command(_binary()), "--list-langs"], capture_output=True, text=True, timeout=30).stdout
        have = {ln.strip() for ln in out.splitlines()[1:]}
    except (OSError, subprocess.SubprocessError):
        have = set()
    use = [lg for lg in want if lg in have] or ["eng"]
    return "+".join(use)


def available() -> bool:
    return _binary() is not None


def dpi() -> int:
    return int(os.environ.get("RAG_OCR_DPI", "300"))


_ARABIC = re.compile(r"[\u0621-\u064a]")
_TAIL = re.compile(r"\d{3}[.,٫]\d{2}")


def _arabic_line(words):
    """Use image geometry to recover thousands groups emitted in RTL word order."""
    result = []
    i = 0
    while i < len(words):
        x, width, token = words[i]
        end = i + 1
        if _TAIL.fullmatch(token.lstrip("()")):
            while end < len(words) and end - i <= 4:
                left, size, part = words[end]
                if not re.fullmatch(r"\d{1,3}(?:\)[.,]?)?", part) or not 0 <= x - (left + size) <= width * 0.35:
                    break
                x = left
                end += 1
                if len(part) != 3:
                    break
        if end > i + 1:
            groups = [t for _, _, t in reversed(words[i:end])]
            head = groups[0].split(")")[0]
            suffix = groups[0][len(head):]
            groups[0] = ("(" if token.startswith(("(", ")")) else "") + head
            groups[-1] = token.lstrip("()") + suffix
            result.extend(groups)
        else:
            result.append(token)
        i = end
    return " ".join(result)


def _layout_text(tsv):
    lines = {}
    for row in tsv.splitlines():
        cells = row.split("\t", 11)
        if len(cells) != 12 or cells[0] != "5":
            continue
        text = cells[-1].replace("\u200e", "").replace("\u200f", "").strip()
        if not text:
            continue
        try:
            word = (int(cells[6]), int(cells[8]), text)
        except ValueError:
            continue
        lines.setdefault(tuple(cells[1:5]), []).append(word)
    return "\n".join(_arabic_line(line) if any(_ARABIC.search(w[2]) for w in line)
                     else " ".join(w[2] for w in line) for line in lines.values())


def ocr_png(png: bytes, timeout: int = 180) -> str:
    """Text of one page image (PNG bytes); '' on failure."""
    exe = _binary()
    if not exe:
        return ""
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}      # one core per page, bounded memory
    deadline = time.monotonic() + timeout
    langs = _langs()

    def read(*flags):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return ""
        r = subprocess.run([*_command(exe), "stdin", "stdout", "-l", langs, *flags], input=png,
                           capture_output=True, timeout=remaining, env=env)
        return r.stdout.decode("utf-8", "replace") if r.returncode == 0 else ""

    first = ""
    try:
        first = read("--psm", "3")
        if "ara" in langs.split("+") and os.getenv("RAG_OCR_ARABIC_RETRY", "1") != "0":
            count = len(_ARABIC.findall(first))
            if count >= 20 and count >= len(first) * 0.25:
                other = _layout_text(read("--psm", "6", "tsv"))
                if len(_ARABIC.findall(other)) >= count * 0.95 and len(other) >= len(first) * 0.85:
                    return other
    except (OSError, subprocess.SubprocessError):
        pass
    return first


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in _BLANKS.split(text) if p.strip()]
