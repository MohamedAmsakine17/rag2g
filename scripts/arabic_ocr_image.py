"""Create a local Tesseract worker using the high-accuracy Arabic language file."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile
import urllib.request

URL = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/ara.traineddata"
DIGEST = "ab9d157d8e38ca00e7e39c7d5363a5239e053f5b0dbdb3167dde9d8124335896"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="rag2g:ao-ocr", help="local Debian Tesseract 5 image with ara, fra, eng")
    parser.add_argument("--file", type=Path, help="use a pre-fetched ara.traineddata")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-zA-Z0-9._/@:-]*", args.base):
        parser.error("invalid base image")
    subprocess.run(["docker", "image", "inspect", args.base], stdout=subprocess.DEVNULL, check=True)
    if args.file:
        data = args.file.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=90) as response:
            data = response.read(16 * 1024**2)
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("unexpected Arabic model digest")
    with tempfile.TemporaryDirectory() as work:
        (Path(work) / "ara.traineddata").write_bytes(data)
        (Path(work) / "Dockerfile").write_text(
            f"FROM {args.base}\n"
            "COPY ara.traineddata /usr/share/tesseract-ocr/5/tessdata/ara.traineddata\n"
            "ENV OMP_THREAD_LIMIT=1\n"
            'ENTRYPOINT ["tesseract"]\n', encoding="utf8")
        subprocess.run(["docker", "build", "--network=none", "-t", "rag2g:arabic-best", work], check=True)


if __name__ == "__main__":
    main()
