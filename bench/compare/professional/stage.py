"""Assemble the pinned source files from a local mirror or the publisher."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--mirror", type=Path, help="Existing directory of prefixed source files")
    args = parser.parse_args()
    rows = json.loads((HERE / "manifest.json").read_text(encoding="utf8"))
    args.target.mkdir(parents=True, exist_ok=True)
    if set(p.name for p in args.target.iterdir()) - {row["name"] for row in rows}:
        raise ValueError("Unexpected files in corpus directory")
    for row in rows:
        dest = args.target / row["name"]
        if dest.exists():
            data = dest.read_bytes()
        elif args.mirror and (args.mirror / dest.name).exists():
            data = (args.mirror / dest.name).read_bytes()
        elif row["url"]:
            with urlopen(row["url"], timeout=60) as response:
                data = response.read()
        else:
            data = (HERE.parents[2] / row["local"].replace(chr(92), "/")).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Edition changed for {dest.name}. Supply the original via --mirror.")
        if not dest.exists():
            dest.write_bytes(data)
    print(f"Verified {len(rows)} files")


if __name__ == "__main__":
    main()
