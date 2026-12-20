"""Download the default embedding model (IBM granite-embedding-97m-multilingual-r2, Apache-2.0,
official int8 ONNX build, ~98 MB). rag2g also does this by itself on first run.

usage: python scripts/download_model.py [target_dir]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag2g.paths import download_model  # noqa: E402

if __name__ == "__main__":
    print(download_model(Path(sys.argv[1]) if len(sys.argv) > 1 else None))
    print("ok")
