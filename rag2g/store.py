"""One SQLite file per collection: documents, chunks, FTS5, sqlite-vec int8 vectors,
entities and mentions. The graph matrices are derived data saved next to it.

Why one file: RAM stays flat as the corpus grows (data lives in the OS page cache,
which the kernel can reclaim), backup = copy a folder, deletes are transactional.
cache_size / mmap_size are capped so the process RSS stays predictable.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    import numpy as np
    from .graph import Graph

from .text import TEXT_FORMAT, chunk_lang, detect_lang, label_terms, latin_lang, stem_text

log = logging.getLogger("rag2g.store")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS agent_memory(
  id INTEGER PRIMARY KEY AUTOINCREMENT, agent TEXT NOT NULL, key TEXT NOT NULL,
  kind TEXT NOT NULL, value TEXT NOT NULL, source TEXT NOT NULL,
  created REAL NOT NULL, expires REAL, active INTEGER NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS memory_current ON agent_memory(agent,key) WHERE active=1;
CREATE INDEX IF NOT EXISTS memory_history ON agent_memory(agent,key,id);
CREATE INDEX IF NOT EXISTS memory_snapshot ON agent_memory(agent,kind DESC,id DESC) WHERE active=1;
CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(key,value);
CREATE TABLE IF NOT EXISTS documents(
  id INTEGER PRIMARY KEY, doc_key TEXT UNIQUE NOT NULL, name TEXT NOT NULL, sha256 TEXT,
  pages INTEGER, pages_without_text INTEGER, n_chunks INTEGER, meta TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL REFERENCES documents(id),
  ordinal INTEGER, context TEXT, text TEXT, kind TEXT, page_start INTEGER, page_end INTEGER, lang TEXT);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id, ordinal);
CREATE TABLE IF NOT EXISTS embedding_keys(
  chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE, digest BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS embedding_digest ON embedding_keys(digest);
CREATE TABLE IF NOT EXISTS ingestion_keys(
  doc_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE, digest TEXT NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(stem, tokenize="unicode61 remove_diacritics 2");
CREATE TABLE IF NOT EXISTS entities(
  id INTEGER PRIMARY KEY, key TEXT UNIQUE NOT NULL, label TEXT, type TEXT, df INTEGER DEFAULT 0);
CREATE VIRTUAL TABLE IF NOT EXISTS entities_fts USING fts5(label, tokenize="unicode61 remove_diacritics 2");
CREATE TABLE IF NOT EXISTS mentions(
  entity_id INTEGER NOT NULL, chunk_id INTEGER NOT NULL, tf INTEGER NOT NULL,
  PRIMARY KEY(entity_id, chunk_id)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS mentions_chunk ON mentions(chunk_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts_vocab USING fts5vocab(chunks_fts, 'row');
CREATE TABLE IF NOT EXISTS aliases(
  doc_id INTEGER NOT NULL, a TEXT NOT NULL, b TEXT NOT NULL, PRIMARY KEY(doc_id, a, b)) WITHOUT ROWID;
"""


@dataclass
class ChunkRow:
    id: int
    doc_key: str
    doc_name: str
    ordinal: int
    context: str
    text: str
    kind: str
    page_start: int | None
    page_end: int | None
    document_chunks: int = 0


class Collection:
    def __init__(self, folder: Path, dim: int, embedder_name: str,
                 cache_mb: int = 32, mmap_mb: int = 128, fingerprint: str | None = None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "index.sqlite"
        self.write_lock = threading.Lock()
        self._graph: Graph | None = None
        self._graph_ids: tuple[np.ndarray, np.ndarray] | None = None
        self._entity_canon: np.ndarray | None = None
        self._graph_version = -1
        self._graph_lock = threading.Lock()
        self._overview_lock = threading.Lock()
        self._overview_cache: tuple[int, int | None, dict] | None = None

        db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.db = db
        self._db_lock = threading.RLock()
        self._count_cache = (-1, 0)
        self._answers = OrderedDict()
        self._answer_bytes = 0
        self._answer_version = None
        self.has_vectors = bool(dim)
        self.read_only = False
        try:
            self._initialize(dim, embedder_name, cache_mb, mmap_mb, fingerprint)
        except BaseException:
            db.close()
            raise

    def _initialize(self, dim, embedder_name, cache_mb, mmap_mb, fingerprint):
        db = self.db
        if dim:
            import sqlite_vec
            db.enable_load_extension(True)
            try:
                sqlite_vec.load(db)
            finally:
                db.enable_load_extension(False)
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='meta'").fetchone():
            stored = self.get_meta("embedder")
            if stored:
                info = json.loads(stored)
                if not dim and info["dim"]:
                    # Search an existing vector collection without loading its native
                    # extension. Never let lexical writes leave vec0 out of sync.
                    self.read_only = True
                    db.execute("PRAGMA query_only=ON")
                    return
                if info["name"] != embedder_name or info["dim"] != dim:
                    raise ValueError("collection indexing mode or model differs. Use a separate collection or reindex")
                if info.get("fingerprint") and info["fingerprint"] != fingerprint:
                    raise ValueError("embedding configuration changed. Reindex into a new collection")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute(f"PRAGMA cache_size=-{cache_mb * 1024}")
        db.execute(f"PRAGMA mmap_size={mmap_mb * 1024 * 1024}")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(SCHEMA)
        if "lang" not in {r[1] for r in db.execute("PRAGMA table_info(chunks)")}:
            db.execute("ALTER TABLE chunks ADD COLUMN lang TEXT")        # collections from before v0.3
        # chunks per language (cross-language prior): an index-only count instead of reading every
        # chunk row (seconds on a cold 200k collection, measured)
        db.execute("CREATE INDEX IF NOT EXISTS chunks_lang ON chunks(lang)")
        if dim:
            db.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0("
                       f"chunk_id integer primary key, emb int8[{dim}] distance_metric=cosine)")
        if self.get_meta("embedder") is None:
            self.set_meta("embedder", json.dumps({"name": embedder_name, "dim": dim, "fingerprint": fingerprint}))
        tf = self.get_meta("text_format")
        if tf != TEXT_FORMAT:
            if self.chunk_count() == 0:
                self.set_meta("text_format", TEXT_FORMAT)
            else:       # stems changed (e.g. v0.2 indexes had no Arabic normalisation)
                log.warning("collection %s was indexed with text format %s (current %s): re-ingest it "
                            "for full keyword-search quality", self.folder, tf or "1", TEXT_FORMAT)

    # ------------------------------------------------------------------ meta
    @property
    def memory(self):
        from .memory import AgentMemory
        return AgentMemory(self)

    def get_meta(self, k: str) -> str | None:
        r = self.db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return r[0] if r else None

    def set_meta(self, k: str, v: str) -> None:
        self.db.execute("INSERT INTO meta(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, v))

    def _bump_version(self) -> None:
        self._answers.clear()
        self._answer_bytes = 0
        v = int(self.get_meta("data_version") or 0) + 1
        self.set_meta("data_version", str(v))

    def data_version(self) -> int:
        return int(self.get_meta("data_version") or 0)

    def cached_query(self, key):
        """Use the persistent document revision, including writes from other processes."""
        with self._db_lock:
            version = self.data_version()
            if version != self._answer_version:
                self._answers.clear()
                self._answer_bytes = 0
                self._answer_version = version
            payload = self._answers.get(key)
            if payload is not None:
                self._answers.move_to_end(key)
        return version, json.loads(payload) if payload is not None else None

    def cache_query(self, key, version, result, budget):
        payload = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode()
        size = len(key) + len(payload)
        if size > budget:
            return
        with self._db_lock:
            if version != self.data_version() or key in self._answers:
                return
            while self._answer_bytes + size > budget or len(self._answers) >= 128:
                old, data = self._answers.popitem(last=False)
                self._answer_bytes -= len(old) + len(data)
            self._answers[key] = payload
            self._answer_bytes += size

    # ------------------------------------------------------------------ write
    def find_document(self, doc_key: str) -> dict | None:
        with self._db_lock:
            if self.read_only:
                r = self.db.execute("SELECT id,name,sha256,n_chunks,NULL FROM documents WHERE doc_key=?",
                                    (doc_key,)).fetchone()
            else:
                r = self.db.execute("SELECT id,name,sha256,n_chunks,digest FROM documents "
                                    "LEFT JOIN ingestion_keys ON doc_id=id WHERE doc_key=?", (doc_key,)).fetchone()
        return dict(zip(("id", "name", "sha256", "n_chunks", "ingestion_key"), r)) if r else None

    def reusable_vectors(self, keys: list[bytes]) -> dict[bytes, np.ndarray]:
        """Fetch one live occurrence per exact input, within this collection only."""
        import numpy as np
        with self._db_lock:
            marks = ",".join("?" * len(keys))
            rows = self.db.execute(
                f"SELECT digest,emb FROM (SELECT digest,MIN(chunk_id) AS chunk_id FROM embedding_keys "
                f"WHERE digest IN ({marks}) GROUP BY digest) AS k JOIN chunks_vec v ON v.chunk_id=k.chunk_id", keys)
            return {key: np.frombuffer(blob, dtype=np.int8) for key, blob in rows}

    def add_document(self, doc_key: str, name: str, sha256: str, pages: int, pages_without_text: int,
                     chunks: list, vectors_i8: np.ndarray | None, entity_counts: list, meta: dict | None = None,
                     aliases: list[tuple[str, str]] | None = None, *, embedding_keys: list[bytes] | None = None,
                     ingestion_key: str | None = None) -> int:
        """chunks: list[Chunk]; entity_counts: list[Counter[Entity,int]] aligned with chunks;
        aliases: (key_a, key_b) pairs that name the same thing (merged when the graph is built)."""
        if self.has_vectors != (vectors_i8 is not None) or (self.has_vectors and len(vectors_i8) != len(chunks)):
            raise ValueError("incomplete or incompatible document vectors")
        if vectors_i8 is not None:
            import numpy as np
        sample = "\n".join(ch.text for ch in chunks[:200])
        doc_lang = latin_lang(sample) or "fr"          # for chunks too short to tell (tables)
        doc_main = detect_lang(sample) or doc_lang
        meta = {**(meta or {})}
        meta.setdefault("lang", doc_main)
        with self.write_lock, self._db_lock:
            cur = self.db.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                old = cur.execute("SELECT id FROM documents WHERE doc_key=?", (doc_key,)).fetchone()
                if old:
                    self._delete_doc_rows(cur, old[0])
                cur.execute("INSERT INTO documents(doc_key,name,sha256,pages,pages_without_text,n_chunks,meta,created_at)"
                            " VALUES(?,?,?,?,?,?,?,?)",
                            (doc_key, name, sha256, pages, pages_without_text, len(chunks),
                             json.dumps(meta or {}, ensure_ascii=False), time.time()))
                doc_id = cur.lastrowid
                if ingestion_key:
                    cur.execute("INSERT INTO ingestion_keys VALUES(?,?)", (doc_id, ingestion_key))
                df_delta: dict[int, int] = {}
                for i, (ch, ents) in enumerate(zip(chunks, entity_counts, strict=True)):
                    cur.execute("INSERT INTO chunks(doc_id,ordinal,context,text,kind,page_start,page_end,lang)"
                                " VALUES(?,?,?,?,?,?,?,?)",
                                (doc_id, ch.ordinal, ch.context, ch.text, ch.kind, ch.page_start, ch.page_end,
                                 chunk_lang(ch.text, doc_main)))
                    cid = cur.lastrowid
                    cur.execute("INSERT INTO chunks_fts(rowid, stem) VALUES(?,?)",
                                (cid, stem_text(ch.context + "\n" + ch.text, latin_lang(ch.text) or doc_lang)))
                    if vectors_i8 is not None:
                        cur.execute("INSERT INTO chunks_vec(chunk_id, emb) VALUES(?, vec_int8(?))",
                                    (cid, np.ascontiguousarray(vectors_i8[i], dtype=np.int8).tobytes()))
                        if embedding_keys:
                            cur.execute("INSERT INTO embedding_keys VALUES(?,?)", (cid, embedding_keys[i]))
                    in_chunk: set[int] = set()       # one key may come with several labels
                    for ent, tf in ents.items():
                        eid = self._entity_id(cur, ent)
                        cur.execute("INSERT INTO mentions(entity_id,chunk_id,tf) VALUES(?,?,?) "
                                    "ON CONFLICT(entity_id,chunk_id) DO UPDATE SET tf=tf+excluded.tf", (eid, cid, tf))
                        if eid not in in_chunk:
                            in_chunk.add(eid)
                            df_delta[eid] = df_delta.get(eid, 0) + 1
                cur.executemany("UPDATE entities SET df=df+? WHERE id=?", [(d, e) for e, d in df_delta.items()])
                cur.executemany("INSERT OR IGNORE INTO aliases(doc_id,a,b) VALUES(?,?,?)",
                                [(doc_id, a, b) for a, b in set(aliases or [])])
                self._bump_version()
                cur.execute("COMMIT")
            except BaseException:
                cur.execute("ROLLBACK")
                raise
        return doc_id

    def _entity_id(self, cur, ent) -> int:
        r = cur.execute("SELECT id FROM entities WHERE key=?", (ent.key,)).fetchone()
        if r:
            return r[0]
        cur.execute("INSERT INTO entities(key,label,type,df) VALUES(?,?,?,0)", (ent.key, ent.label[:200], ent.type))
        eid = cur.lastrowid
        cur.execute("INSERT INTO entities_fts(rowid,label) VALUES(?,?)", (eid, label_terms(ent.label)))
        return eid

    def _delete_doc_rows(self, cur, doc_id: int) -> None:
        ids = [r[0] for r in cur.execute("SELECT id FROM chunks WHERE doc_id=?", (doc_id,))]
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            q = ",".join("?" * len(part))
            cur.execute(f"UPDATE entities SET df=df-(SELECT COUNT(*) FROM mentions m WHERE m.entity_id=entities.id "
                        f"AND m.chunk_id IN ({q})) WHERE id IN (SELECT entity_id FROM mentions WHERE chunk_id IN ({q}))",
                        part + part)
            cur.execute(f"DELETE FROM mentions WHERE chunk_id IN ({q})", part)
            cur.execute(f"DELETE FROM chunks_fts WHERE rowid IN ({q})", part)
            if self.has_vectors:
                cur.execute(f"DELETE FROM chunks_vec WHERE chunk_id IN ({q})", part)
        cur.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        cur.execute("DELETE FROM aliases WHERE doc_id=?", (doc_id,))
        cur.execute("DELETE FROM documents WHERE id=?", (doc_id,))
        orphans = [r[0] for r in cur.execute("SELECT id FROM entities WHERE df<=0")]
        for i in range(0, len(orphans), 500):
            part = orphans[i:i + 500]
            q = ",".join("?" * len(part))
            cur.execute(f"DELETE FROM entities_fts WHERE rowid IN ({q})", part)
            cur.execute(f"DELETE FROM entities WHERE id IN ({q})", part)

    def delete_document(self, doc_key: str) -> bool:
        if self.read_only:
            raise ValueError("vector collections are read-only in lexical mode")
        with self.write_lock, self._db_lock:
            cur = self.db.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                r = cur.execute("SELECT id FROM documents WHERE doc_key=?", (doc_key,)).fetchone()
                if r:
                    self._delete_doc_rows(cur, r[0])
                    self._bump_version()
                cur.execute("COMMIT")
            except BaseException:
                cur.execute("ROLLBACK")
                raise
        return bool(r)

    # ------------------------------------------------------------------ read
    def documents(self) -> list[dict]:
        cols = ("doc_key", "name", "pages", "pages_without_text", "n_chunks", "meta", "created_at")
        rows = self.db.execute(f"SELECT {','.join(cols)} FROM documents ORDER BY id").fetchall()
        return [dict(zip(cols, r)) | {"meta": json.loads(r[5] or "{}")} for r in rows]

    def stats(self) -> dict:
        q = lambda s: self.db.execute(s).fetchone()[0]  # noqa: E731
        return {"documents": q("SELECT COUNT(*) FROM documents"), "chunks": q("SELECT COUNT(*) FROM chunks"),
                "entities": q("SELECT COUNT(*) FROM entities"), "mentions": q("SELECT COUNT(*) FROM mentions"),
                "size_mb": round(sum(f.stat().st_size for f in self.folder.rglob("*") if f.is_file()) / 2**20, 2)}

    def search_bm25(self, fts_query: str, limit: int) -> list[tuple[int, float]]:
        with self._db_lock:
            try:
                return self.db.execute("SELECT rowid, bm25(chunks_fts) FROM chunks_fts WHERE chunks_fts MATCH ? "
                                       "ORDER BY bm25(chunks_fts) LIMIT ?", (fts_query, limit)).fetchall()
            except sqlite3.OperationalError:
                return []

    def search_vec(self, q_i8: np.ndarray, limit: int) -> list[tuple[int, float]]:
        """[(chunk_id, cosine distance)] nearest first: exact int8 scan (sqlite-vec)."""
        import numpy as np
        with self._db_lock:
            return self.db.execute(
                "SELECT chunk_id, distance FROM chunks_vec WHERE emb MATCH vec_int8(?) AND k=?",
                (np.ascontiguousarray(q_i8, dtype=np.int8).tobytes(), limit)).fetchall()

    def vectors(self, ids: list[int]) -> dict[int, np.ndarray]:
        """Stored int8 embeddings of the given chunks."""
        import numpy as np
        out: dict[int, np.ndarray] = {}
        ids = list(ids)
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            q = ",".join("?" * len(part))
            with self._db_lock:
                for cid, blob in self.db.execute(f"SELECT chunk_id, emb FROM chunks_vec WHERE chunk_id IN ({q})", part):
                    out[cid] = np.frombuffer(blob, dtype=np.int8)
        return out

    def entities_by_keys(self, keys: Iterable[str]) -> list[tuple[int, str, str, int, str]]:
        """(id, label, type, df, key) of the entities whose normalised key is in `keys`."""
        keys = list(dict.fromkeys(keys))
        out = []
        for i in range(0, len(keys), 900):                  # SQLite host-parameter limit
            part = keys[i:i + 900]
            q = ",".join("?" * len(part))
            with self._db_lock:
                out.extend(self.db.execute(f"SELECT id, label, type, df, key FROM entities WHERE key IN ({q})",
                                           part).fetchall())
        return out

    def entities_fuzzy(self, fts_query: str, limit: int) -> list[tuple[int, str, str, int, float, str]]:
        with self._db_lock:
            try:
                return self.db.execute(
                    "SELECT e.id, e.label, e.type, e.df, bm25(entities_fts), e.key FROM entities_fts "
                    "JOIN entities e ON e.id = entities_fts.rowid WHERE entities_fts MATCH ? "
                    "ORDER BY bm25(entities_fts) LIMIT ?", (fts_query, limit)).fetchall()
            except sqlite3.OperationalError:
                return []

    def get_chunks(self, ids: list[int]) -> dict[int, ChunkRow]:
        out: dict[int, ChunkRow] = {}
        ids = list(ids)
        for i in range(0, len(ids), 500):          # SQLite host-parameter limit
            part = ids[i:i + 500]
            q = ",".join("?" * len(part))
            with self._db_lock:
                rows = self.db.execute(
                    f"SELECT c.id, d.doc_key, d.name, c.ordinal, c.context, c.text, c.kind, c.page_start, "
                    f"c.page_end, d.n_chunks FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE c.id IN ({q})", part).fetchall()
            out.update({r[0]: ChunkRow(*r) for r in rows})
        return out

    def document_leads(self, keys: list[str]) -> dict[str, str]:
        """Short document identity hints, restricted to already selected files."""
        out = {}
        with self._db_lock:
            for offset in range(0, len(keys), 400):
                part = keys[offset:offset + 400]
                marks = ",".join("?" for _ in part)
                # A short cover line often precedes the subject or author.
                for key, heading, body in self.db.execute(
                        f"SELECT d.doc_key,substr(c.context,1,180),substr(c.text,1,420) "
                        f"FROM documents d JOIN chunks c ON c.doc_id=d.id AND c.ordinal<=1 "
                        f"WHERE d.doc_key IN ({marks}) ORDER BY d.id,c.ordinal", part):
                    if key not in out or len(out[key]) < 120:
                        out[key] = (out.get(key, "") + " " + (heading or "") + " " + body)[:600]
        return out

    def doc_tails(self, chunk_ids: list[int], n: int = 2) -> dict[int, list[int]]:
        """{chunk_id: ids of the last n chunks of its document, last first} (signature blocks
        sit at the end of a document)."""
        out: dict[int, list[int]] = {}
        with self._db_lock:
            for cid in chunk_ids:
                out[cid] = [r[0] for r in self.db.execute(
                    "SELECT id FROM chunks WHERE doc_id=(SELECT doc_id FROM chunks WHERE id=?) "
                    "ORDER BY ordinal DESC LIMIT ?", (cid, n))]
        return out

    def doc_chunks(self, doc_key: str | None = None, around: int | None = None, before: int = 2,
                   after: int = 2, limit: int = 200) -> list[ChunkRow]:
        """Passages of one document in reading order: all of them (up to limit), or the window
        [-before, +after] around chunk id `around`."""
        with self._db_lock:
            if around is not None:
                return [ChunkRow(*r) for r in self.db.execute(
                    "SELECT c.id,d.doc_key,d.name,c.ordinal,c.context,c.text,c.kind,"
                    "c.page_start,c.page_end,d.n_chunks FROM chunks a "
                    "JOIN chunks c ON c.doc_id=a.doc_id JOIN documents d ON d.id=c.doc_id "
                    "WHERE a.id=? AND c.ordinal BETWEEN a.ordinal-? AND a.ordinal+? ORDER BY c.ordinal",
                    (around, before, after))]
            else:
                ids = [x[0] for x in self.db.execute(
                    "SELECT c.id FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE d.doc_key=? "
                    "ORDER BY c.ordinal LIMIT ?", (doc_key, limit))]
        rows = self.get_chunks(ids)
        return [rows[i] for i in ids if i in rows]

    def node_count(self) -> int:
        with self._db_lock:
            return self.db.execute("SELECT (SELECT COUNT(*) FROM chunks) + (SELECT COUNT(*) FROM entities)").fetchone()[0]

    def chunk_count(self) -> int:
        v = self.data_version()
        if self._count_cache[0] != v:
            with self._db_lock:
                self._count_cache = (v, self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        return self._count_cache[1]

    def lang_counts(self) -> dict[str, int]:
        """Chunks per language tag (cached per data version)."""
        v = self.data_version()
        cache = getattr(self, "_lang_cache", (-1, {}))
        if cache[0] != v:
            with self._db_lock:
                cache = (v, dict(self.db.execute("SELECT COALESCE(lang, '?'), COUNT(*) FROM chunks GROUP BY 1")))
            self._lang_cache = cache
        return cache[1]

    def chunk_langs(self, ids: Iterable[int]) -> dict[int, str]:
        """Dominant language of each chunk ('ar' / 'fr' / 'en'; missing = unknown)."""
        out: dict[int, str] = {}
        ids = list(ids)
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            q = ",".join("?" * len(part))
            with self._db_lock:
                out.update((cid, lg) for cid, lg in self.db.execute(
                    f"SELECT id, lang FROM chunks WHERE id IN ({q}) AND lang IS NOT NULL", part))
        return out

    def term_doc_freq(self, stems: Iterable[str]) -> dict[str, int]:
        """Number of chunks containing each (already stemmed) term, from the FTS5 vocabulary."""
        stems = list(stems)
        if not stems:
            return {}
        q = ",".join("?" * len(stems))
        with self._db_lock:
            return dict(self.db.execute(f"SELECT term, doc FROM chunks_fts_vocab WHERE term IN ({q})", stems))

    def vocab_near(self, prefix: str, min_len: int, max_len: int, limit: int = 5000) -> list[tuple[str, int]]:
        """Index terms starting with `prefix` within a length range, with their chunk counts."""
        with self._db_lock:
            return self.db.execute(
                "SELECT term, doc FROM chunks_fts_vocab WHERE term >= ? AND term < ? "
                "AND length(term) BETWEEN ? AND ? LIMIT ?",
                (prefix, prefix + "\U0010ffff", min_len, max_len, limit)).fetchall()

    def entity_chunks(self, eids: list[int]) -> list[tuple[int, int]]:
        """(entity_id, chunk_id) mentions of the given entities."""
        out: list[tuple[int, int]] = []
        eids = list(eids)
        for i in range(0, len(eids), 500):
            part = eids[i:i + 500]
            q = ",".join("?" * len(part))
            with self._db_lock:
                out.extend(self.db.execute(f"SELECT entity_id, chunk_id FROM mentions WHERE entity_id IN ({q})", part))
        return out

    def chunk_entity_types(self, chunk_ids: list[int]) -> dict[int, set[str]]:
        out: dict[int, set[str]] = {}
        for i in range(0, len(chunk_ids), 500):
            part = chunk_ids[i:i + 500]
            q = ",".join("?" * len(part))
            with self._db_lock:
                for cid, typ in self.db.execute(
                        f"SELECT DISTINCT m.chunk_id, e.type FROM mentions m JOIN entities e ON e.id=m.entity_id "
                        f"WHERE m.chunk_id IN ({q})", part):
                    out.setdefault(cid, set()).add(typ)
        return out

    def chunk_entities(self, chunk_ids: list[int]) -> dict[int, list[tuple[str, str]]]:
        if not chunk_ids:
            return {}
        q = ",".join("?" * len(chunk_ids))
        out: dict[int, list[tuple[str, str]]] = {}
        with self._db_lock:
            for cid, label, typ in self.db.execute(
                    f"SELECT m.chunk_id, e.label, e.type FROM mentions m JOIN entities e ON e.id=m.entity_id "
                    f"WHERE m.chunk_id IN ({q}) ORDER BY e.df DESC", chunk_ids):
                out.setdefault(cid, []).append((label, typ))
        return out

    # ------------------------------------------------------------------ graph
    def overview(self, topics: int | None = None) -> dict:
        """Keep one snapshot per open collection. Versions restart after a drop."""
        if not self.has_vectors:
            raise ValueError("overview requires a vector index")
        from .overview import build_overview

        with self._overview_lock:
            version = self.data_version()
            cached = self._overview_cache
            if cached is None or cached[:2] != (version, topics):
                cached = (version, topics, build_overview(self, topics))
                self._overview_cache = cached
            return deepcopy(cached[2])

    def graph(self) -> tuple[Graph, np.ndarray, np.ndarray] | None:
        """Graph for the current data version; rebuilt lazily after writes."""
        from .graph import GRAPH_FORMAT, Graph
        import numpy as np
        version = self.data_version()
        with self._graph_lock:
            if self._graph is not None and self._graph_version == version:
                return self._graph, *self._graph_ids
            gdir = self.folder / "graph"
            stamp = f"{version}/{GRAPH_FORMAT}"      # data version + build rules
            if (gdir / "version.txt").exists() and (gdir / "version.txt").read_text() == stamp:
                g = Graph.load(gdir)
                ids = (np.load(gdir / "chunk_ids.npy"), np.load(gdir / "entity_ids.npy"))
                self._entity_canon = np.load(gdir / "entity_canon.npy")
            else:
                g, ids, canon = self._build_graph()
                if not self.read_only:
                    g.save(gdir)
                    np.save(gdir / "chunk_ids.npy", ids[0])
                    np.save(gdir / "entity_ids.npy", ids[1])
                    np.save(gdir / "entity_canon.npy", canon)
                    (gdir / "version.txt").write_text(stamp)
                self._entity_canon = canon
            self._graph, self._graph_ids, self._graph_version = g, ids, version
            # chunk_ids are in (doc, ordinal) order; keep a sorted view for id -> position
            self._chunk_order = np.argsort(ids[0])
            self._chunk_sorted = ids[0][self._chunk_order]
            return g, *ids

    def entity_positions(self, eids: list[int]) -> list[int]:
        """Canonical (alias-merged) graph position of each entity id (-1 if unknown)."""
        import numpy as np
        if not eids or self._graph_ids is None:
            return [-1] * len(eids)
        ent_ids = self._graph_ids[1]
        a = np.asarray(eids, dtype=np.int64)
        p = np.clip(np.searchsorted(ent_ids, a), 0, max(len(ent_ids) - 1, 0))
        ok = ent_ids[p] == a if len(ent_ids) else np.zeros(len(a), dtype=bool)
        return [int(self._entity_canon[i]) if k else -1 for i, k in zip(p, ok)]

    def alias_members(self, eids: list[int]) -> dict[int, int]:
        """Entities merged with the given ones by aliases (shared node in the graph):
        {member entity id: the given entity id it belongs to}. Call after graph()."""
        import numpy as np
        out = {e: e for e in eids}
        if not eids or self._graph_ids is None or self._entity_canon is None:
            return out
        ent_ids, canon = self._graph_ids[1], self._entity_canon
        pos = self.entity_positions(list(eids))
        groups = {c: e for e, c in zip(eids, pos) if c >= 0}
        if not groups:
            return out
        hit = np.nonzero(np.isin(canon, np.fromiter(groups, dtype=np.int64)))[0]
        for i in hit:
            out.setdefault(int(ent_ids[i]), groups[int(canon[i])])
        return out

    def chunk_positions(self, cids: list[int]) -> list[int]:
        """Dense graph position of each chunk id (-1 if unknown). Call after graph()."""
        import numpy as np
        if not cids or self._graph_ids is None:
            return [-1] * len(cids)
        a = np.asarray(cids, dtype=np.int64)
        p = np.clip(np.searchsorted(self._chunk_sorted, a), 0, len(self._chunk_sorted) - 1)
        ok = self._chunk_sorted[p] == a
        return [int(self._chunk_order[i]) if k else -1 for i, k in zip(p, ok)]

    def _build_graph(self) -> tuple[Graph, tuple[np.ndarray, np.ndarray]]:
        from .graph import Graph
        import numpy as np
        def fetch(sql: str, cols: int) -> np.ndarray:   # batched -> no giant list of Python tuples
            parts = []
            cur = self.db.execute(sql)
            while True:
                rows = cur.fetchmany(100_000)
                if not rows:
                    break
                parts.append(np.array(rows, dtype=np.int64 if cols == 2 else np.int32).reshape(-1, cols))
            return np.concatenate(parts) if parts else np.zeros((0, cols), dtype=np.int64)

        with self._db_lock:
            ch = fetch("SELECT id, doc_id FROM chunks ORDER BY doc_id, ordinal", 2)
            ent_ids = fetch("SELECT id, 0 FROM entities ORDER BY id", 2)[:, 0].copy()
            parts = [fetch("SELECT entity_id, chunk_id, tf FROM mentions", 3)]
            alias_pairs = self.db.execute(
                "SELECT ea.id, eb.id FROM aliases al JOIN entities ea ON ea.key=al.a "
                "JOIN entities eb ON eb.key=al.b").fetchall()
        mentions = parts[0]
        del parts
        chunk_ids, doc_of_chunk = ch[:, 0].copy(), ch[:, 1].copy()
        del ch
        n_e, n_c = len(ent_ids), len(chunk_ids)

        # alias merge (union-find): "SNTR" and "Nord Travaux & Réseaux" become one node
        parent = np.arange(n_e)

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        touched = set()
        for a, b in alias_pairs:
            pa, pb = np.searchsorted(ent_ids, a), np.searchsorted(ent_ids, b)
            if pa < n_e and pb < n_e and ent_ids[pa] == a and ent_ids[pb] == b:
                ra, rb = find(int(pa)), find(int(pb))
                touched.update((int(pa), int(pb)))
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
        canon = np.arange(n_e, dtype=np.int64)
        for i in touched:                       # only alias members can differ from identity
            canon[i] = find(i)

        # dense indices: chunks in (doc, ordinal) order so seq edges are neighbours
        order = np.argsort(chunk_ids)
        if len(mentions):
            c_pos = order[np.searchsorted(chunk_ids[order], mentions[:, 1])].astype(np.int32)
            e_pos = canon[np.searchsorted(ent_ids, mentions[:, 0])].astype(np.int32)
            tf = mentions[:, 2]
            del mentions
            if (canon != np.arange(n_e)).any():
                # aliases can make the same (entity, chunk) appear twice: sum their tf
                key = e_pos.astype(np.int64) * n_c + c_pos
                uniq, inv = np.unique(key, return_inverse=True)
                tf = np.bincount(inv, weights=tf).astype(np.int32)
                e_pos, c_pos = (uniq // n_c).astype(np.int32), (uniq % n_c).astype(np.int32)
                del key, uniq, inv
            mentions = np.stack([e_pos, c_pos, tf], axis=1)
            del e_pos, c_pos, tf
        g = Graph.build(mentions, n_e, n_c, doc_of_chunk)
        return g, (chunk_ids, ent_ids), canon

    def close(self) -> None:
        self._answers.clear()
        self._answer_bytes = 0
        self.db.close()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()
