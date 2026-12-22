"""Regenerate the optional bundled lookup tables from the organization lexicon."""
import gzip
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag2g.concepts import COMPILED, _compile_lexicon, _lexicon, _lexicon_tag


if __name__ == "__main__":
    tables = _compile_lexicon()
    lines = [_lexicon_tag() + "\n"]
    for group, table in enumerate(tables):
        lines.extend(f"{group}\t{word}\t{cid}\n" for word, cid in sorted(table.items()))
    COMPILED.write_bytes(gzip.compress("".join(lines).encode(), mtime=0))
    assert _lexicon() == tables
    print(COMPILED.name, COMPILED.stat().st_size, "bytes")
