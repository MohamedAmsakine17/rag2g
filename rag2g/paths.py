"""Where data and models live, and the first-run model download.

- RAG_DATA_DIR / RAG_MODELS_DIR win when set.
- In a source checkout (the folder holding pyproject.toml): ./data and ./models, as before.
- When installed with pip: a per-user folder (%LOCALAPPDATA%\\rag2g on Windows, ~/.local/share/rag2g
  elsewhere, or $XDG_DATA_HOME/rag2g).
The default embedding model (~98 MB) is downloaded on first use when missing.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

_PKG = Path(__file__).resolve().parent
_CHECKOUT = _PKG.parent if (_PKG.parent / "pyproject.toml").exists() and (_PKG.parent / "rag2g").is_dir() else None


def user_dir() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "rag2g"


def data_dir() -> Path:
    if os.environ.get("RAG_DATA_DIR"):
        return Path(os.environ["RAG_DATA_DIR"])
    return (_CHECKOUT / "data") if _CHECKOUT else user_dir() / "data"


def models_dir() -> Path:
    if os.environ.get("RAG_MODELS_DIR"):
        return Path(os.environ["RAG_MODELS_DIR"])
    return (_CHECKOUT / "models") if _CHECKOUT else user_dir() / "models"


# ------------------------------------------------------------------ default model download
# IBM granite-embedding-97m-multilingual-r2 (Apache-2.0), official int8 ONNX build
MODEL_NAME = "granite-97m-r2"
REPO = "ibm-granite/granite-embedding-97m-multilingual-r2"
FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "sentence_bert_config.json",
         "1_Pooling/config.json", "onnx/model_quint8_avx2.onnx"]
BASE = f"https://huggingface.co/{REPO}/resolve/main/"


def _remote_size(url: str) -> int | None:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        n = r.headers.get("Content-Length")
        return int(n) if n else None


def _fetch(url: str, dest: Path, attempts: int = 8) -> None:
    """Resumable, size-checked download (this kind of link drops large files at times)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = _remote_size(url)
    for i in range(attempts):
        have = dest.stat().st_size if dest.exists() else 0
        if size is not None and have == size:
            return
        if size is not None and have > size:
            dest.unlink()
            have = 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "ab" if have else "wb") as f:
                while True:
                    block = r.read(1 << 20)
                    if not block:
                        break
                    f.write(block)
            if size is None:
                return
        except OSError as e:
            print(f"  retry {i + 1}: {e}", file=sys.stderr)
            time.sleep(2)
    if size is not None and dest.stat().st_size != size:
        raise SystemExit(f"download incomplete: {dest}")


def download_model(target: Path | None = None) -> Path:
    target = Path(target or models_dir() / MODEL_NAME)
    for f in FILES:
        dest = target / (Path(f).name if f.startswith("onnx/") else f)
        if not dest.exists() or dest.stat().st_size == 0 or f.endswith(".onnx"):
            print(f"  {f} -> {dest}", file=sys.stderr)
            _fetch(BASE + f, dest)
    pooling = json.loads((target / "1_Pooling" / "config.json").read_text())
    assert pooling.get("pooling_mode_cls_token"), "expected CLS pooling"
    return target


def ensure_model(root: Path, name: str) -> None:
    """Download the default model on first use; other models must be installed by hand."""
    folder = root / name
    if any(folder.glob("*.onnx")) and (folder / "tokenizer.json").exists():
        return
    if name != MODEL_NAME:
        raise SystemExit(f"embedding model not found in {folder}")
    print(f"rag2g: first run, downloading the embedding model (~98 MB) to {folder} ...", file=sys.stderr)
    download_model(folder)
