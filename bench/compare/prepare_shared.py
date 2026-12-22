"""Build a shared document index and export its exact passage boundaries and vectors."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rag2g.engine import default_engine


def prepare(corpus, target):
    target.mkdir(parents=True, exist_ok=False)
    engine = default_engine(target)
    try:
        files = sorted(f for f in corpus.iterdir() if f.is_file())
        for f in files:
            result = engine.ingest("bench", "shared", f.name, f, doc_key=f.name)
            if result.status != "indexed":
                raise RuntimeError((f.name, result.status, result.error))
        col = engine.collection("bench", "shared")
        ids = [i for i, in col.db.execute("SELECT id FROM chunks ORDER BY id")]
        rows, vectors = col.get_chunks(ids), col.vectors(ids)
        if {r.doc_key for r in rows.values()} != {f.name for f in files}:
            raise ValueError("Some files have no searchable passages")
        with (target / "shared.jsonl").open("w", encoding="utf8") as stream:
            for i in ids:
                r = rows[i]
                record = dict(id=i, file=r.doc_key, text=r.context + "\n" + r.text,
                              vector=vectors[i].tolist())
                print(json.dumps(record, ensure_ascii=False), file=stream)
        (target / "fingerprint").write_text(engine.embedder.fingerprint)
        print(len(files), "files,", len(ids), "passages")
    finally:
        engine.close()


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
