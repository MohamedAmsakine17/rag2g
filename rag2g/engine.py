"""Ingestion and retrieval over collections.

Retrieval ("graph" mode, the default):
  1. dense (sqlite-vec int8) -> top C chunks
  2. multilingual BM25 (FTS5) with dense-assisted spelling -> top C chunks
  3. hybrid = normalized score fusion (optional RRF)
  4. query entities: exact normalised keys + fuzzy label match (entities_fts)
  5. PPR on the entity<->chunk graph seeded by top hybrid chunks + query entities
  5b. entity: chunks that mention an entity the question names exactly (ID, amount, name...)
  6. bridge (multi-hop): entities on the lines of the top chunks that match the question
     -> chunks mentioning them, boosted when they hold the asked type (see bridge.py)
  7. final = weighted score fusion(BM25, dense, PPR, bridge) -> top k chunks + LLM-ready context
Modes "hybrid", "bm25", "dense" skip the graph (useful for evaluation / A-B).
"""
from __future__ import annotations

import fnmatch
import gc
import hashlib
import json
import math
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from .embed import OnnxEmbedder

from .bridge import answer_types, content_stems, find_bridges, idf_table, number_terms, rank_hop2, signature_lines
from .chunking import chunk_blocks
from .extract import Entity, EntityExtractor, extract_aliases, extract_bilingual_aliases, name_ngram_keys, translit_key
from .parsing import SUPPORTED, ParseReport, parse
from .store import Collection, sha256_bytes
from .text import (TEXT_FORMAT, detect_lang, edit_distance, fold, fts_query, is_arabic,
                   is_stop, query_forms, query_word_forms, stem, stem_text, tokens)

_NAME_OK = re.compile(r"^(?!\.+$)[A-Za-z0-9_.\-]{1,64}$")     # not "." or ".." (path escape)
RRF_K = 60
_EXACT_ONLY_TYPES = {"reference", "montant", "date", "telephone", "email", "url", "iban"}


@dataclass
class QueryOptions:
    top_k: int = 5
    mode: str = "graph"                 # graph | lexical_graph | hybrid | bm25 | dense
    candidates: int = 50
    max_context_chars: int = 6000
    w_bm25: float = 1.0
    w_dense: float = 1.0
    w_graph: float = 0.5                # tuned on bench/questions.json (see README "Evaluation")
    ppr_seeds: int = 10
    ppr_alpha: float = 0.15
    entity_seed_share: float = 0.3      # share of PPR restart mass on query entities
    fusion: str = "score"               # score | rrf
    max_per_doc: int = 3                # diversity cap (0 = off)
    w_entity: float = 0.5               # chunks mentioning an exactly-matched query entity
    w_bridge: float = 0.0               # weight of the bridge list in the fusion (dev: >0 costs MRR)
    bridge_hop1: int = 8                # top hybrid chunks whose lines are scanned for bridges
    entity_max_df: float = 0.02         # entity list: skip entities in more than this share of chunks
    entity_min_df_cap: int = 50         #   ... but always allow up to this many
    bridge_max_df: int = 50             # bridge entities mentioned in more chunks are not selective
    bridge_max_candidates: int = 300    # hop-2 chunks scored per query (strongest bridges first)
    bridge_slot: bool = True            # best confident hop-2 chunk not in the top k-1 gets the last slot
    bridge_slot_pool: int = 3           #   ... looked for among the first N hop-2 chunks
    bridge_sign_docs: int = 4           # "who signed": signature blocks of the top N documents are read
    cross_lang: float = 0.8             # a chunk in another language than the question cannot match
                                        # its words: it gets this x its dense score as keyword evidence
    alt_bridge: bool = True                # also match multi-hop lines with the alts (v0.3: hurt; v0.3.1 hop 1: c5 multi-hop +3, others =)
    typo_tolerance: bool = True            # misspelt question words also search their nearest index terms
    # only these files: glob patterns on the file name or doc_key, e.g. ["cv_*"] (empty = all)
    files: list[str] = field(default_factory=list)
    alt_queries: list[str] = field(default_factory=list)   # rewrites / translations from the caller's
    alt_weight: float = 1.0                # alt-query scores count this much of the question's own
    alt_own_language: bool = True          # an alt in another language only scores chunks in that language
    alt_dense: bool = False                # alts also search vectors: the multilingual embedder already
    #                                        crosses languages, and on the ML dev set alt vectors cost 0.14
                                        # LLM: searched too, merged per signal (max)
    global_intent: bool = True          # "what are these documents about?": add the topic overview
    docset_intent: bool = True          # "which documents mention X?": one chunk per document,
                                        # led by the chunks that name X (w_entity >= docset_w_entity)
    docset_w_entity: float = 2.0
    bm25_confidence: float = 0.5        # >0: scale the BM25 list by how much of the question's idf
                                        # mass its best hit matches, saturating at this share (0 = off)
    answer_boost: float = 0.0           # relative bonus for passages with the requested answer type
    adaptive: bool = False              # bounded query, document and passage evidence
    verify: bool = False                # withhold passages that fail local evidence checks
    compact: bool = False               # verbatim excerpts for a small agent prompt


@dataclass(frozen=True)
class ResourceLimits:
    """Per-engine ceilings. Zero disables the optional graph and deadline checks."""
    max_file_mb: int = 100
    max_archive_mb: int = 256
    max_archive_members: int = 1000
    max_chunks_per_file: int = 100000
    max_candidates: int = 1000
    max_context_chars: int = 100000
    max_graph_nodes: int = 0
    query_timeout_ms: int = 0
    max_rerank_chunks: int = 48
    query_cache_kb: int = 0

    def __post_init__(self):
        for f in fields(self):
            if getattr(self, f.name) < (0 if f.name in ("max_graph_nodes", "query_timeout_ms", "query_cache_kb") else 1):
                raise ValueError(f"invalid resource limit: {f.name}")

    @classmethod
    def from_env(cls):
        return cls(**{f.name: int(os.getenv("RAG_" + f.name.upper(), f.default)) for f in fields(cls)})


@dataclass
class IngestResult:
    doc_key: str
    name: str
    status: str                         # indexed | unchanged | empty | unsupported | error
    chunks: int = 0
    pages: int = 0
    pages_without_text: int = 0
    pages_ocr: int = 0                  # scanned pages read by the built-in OCR
    entities: int = 0
    skipped: list[str] = field(default_factory=list)
    seconds: float = 0.0
    error: str | None = None
    embedded_chunks: int = 0
    reused_chunks: int = 0


class RagEngine:
    def __init__(self, data_dir: str | Path, embedder: OnnxEmbedder | None, extractor: EntityExtractor | None = None,
                 max_open_collections: int = 16, limits: ResourceLimits | None = None):
        self.data_dir = Path(data_dir)
        self.embedder = embedder
        self.limits = limits or ResourceLimits()
        if max_open_collections < 1:
            raise ValueError("max_open_collections must be positive")
        self.default_mode = "graph" if embedder is not None else "bm25"
        self.extractor = extractor or EntityExtractor()
        self._open: OrderedDict[tuple[str, str], Collection] = OrderedDict()
        self._lock = threading.Lock()
        self.max_open = max_open_collections

    # ------------------------------------------------------------ collections
    def close(self) -> None:
        """Release collection handles after callers have drained in-flight operations."""
        with self._lock:
            for col in self._open.values():
                col.close()
            self._open.clear()
        if self.embedder is not None:
            from .embed import OnnxEmbedder
            if isinstance(self.embedder, OnnxEmbedder):
                self.embedder.close()

    def _folder(self, *names: str) -> Path:
        folder = self.data_dir
        for v in names:
            if not _NAME_OK.fullmatch(v) or (os.name == "nt" and (v.endswith(".") or Path(v).is_reserved())):
                raise ValueError(f"invalid tenant/collection name: {v!r}")
            folder = folder / v
            if folder.is_symlink():
                raise ValueError("tenant and collection folders cannot be symbolic links")
        return folder

    def collection(self, tenant: str, name: str, create: bool = True) -> Collection | None:
        folder = self._folder(tenant, name)
        key = (tenant, name)
        with self._lock:
            if key in self._open:
                self._open.move_to_end(key)
                return self._open[key]
            if not create and not (folder / "index.sqlite").exists():
                return None
            if self.embedder is None:
                col = Collection(folder, 0, "lexical")
            else:
                col = Collection(folder, self.embedder.dim, self.embedder.name,
                                 fingerprint=getattr(self.embedder, "fingerprint", None))
            self._open[key] = col
            while len(self._open) > self.max_open:
                _, old = self._open.popitem(last=False)
                old.close()
            return col

    def list_collections(self, tenant: str) -> list[str]:
        d = self._folder(tenant)
        return sorted(p.parent.name for p in d.glob("*/index.sqlite")
                      if _NAME_OK.fullmatch(p.parent.name) and not p.parent.is_symlink())

    def drop_collection(self, tenant: str, name: str) -> bool:
        import shutil

        folder = self._folder(tenant, name)
        if self.embedder is None:
            existing = self.collection(tenant, name, create=False)
            if existing and existing.read_only:
                raise ValueError("vector collections are read-only in lexical mode")
        with self._lock:
            col = self._open.pop((tenant, name), None)
            if col:
                col.close()
            if folder.exists():
                shutil.rmtree(folder)
                return True
            return False

    # ------------------------------------------------------------ ingest
    def _document_vectors(self, col, chunks, force, result):
        """Only reuse exact rendered inputs with a provider-supplied model fingerprint."""
        if self.embedder is None:
            return None, []
        import numpy as np
        from .embed import to_int8

        vectors = np.empty((len(chunks), self.embedder.dim), dtype=np.int8)
        fingerprint = getattr(self.embedder, "fingerprint", None)
        keys, first = [], {}
        for start in range(0, len(chunks), 64):
            texts = [c.embed_text() for c in chunks[start:start + 64]]
            if not fingerprint:
                vectors[start:start + len(texts)] = to_int8(self.embedder.embed_documents(texts))
                result.embedded_chunks += len(texts)
                continue
            batch = [hashlib.sha256((fingerprint + "\0" + text).encode()).digest() for text in texts]
            keys.extend(batch)
            unique = {key: text for key, text in zip(batch, texts) if key not in first}
            known = col.reusable_vectors(list(unique)) if unique and not force else {}
            missing = [k for k in unique if k not in known]
            if missing:
                new = to_int8(self.embedder.embed_documents([unique[k] for k in missing]))
                known.update(zip(missing, new, strict=True))
            for i, key in enumerate(batch, start):
                source = first.setdefault(key, i)
                vectors[i] = known[key] if source == i else vectors[source]
            result.embedded_chunks += len(missing)
            result.reused_chunks += len(batch) - len(missing)
        return vectors, keys

    def ingest(self, tenant: str, collection: str, name: str, data: bytes | Path,
               doc_key: str | None = None, meta: dict | None = None, force: bool = False,
               ocr: bool = True) -> IngestResult:
        """ocr=False: scans are not read by the built-in OCR (Tesseract) but reported in
        pages_without_text, for the caller to send its own OCR text (olmOCR first)."""
        t0 = time.time()
        doc_key = doc_key or name
        res = IngestResult(doc_key=doc_key, name=name, status="indexed")
        if Path(name).suffix.lower() not in SUPPORTED:
            res.status = "unsupported"
            return res
        limit = self.limits.max_file_mb * 2**20
        if isinstance(data, Path):
            with data.open("rb") as stream:
                size = os.fstat(stream.fileno()).st_size
                if size > limit:
                    raise ValueError("file exceeds input budget")
                raw = stream.read(size + 1)
                if len(raw) != size:
                    raise ValueError("file changed during read")
        else:
            raw = data
        if len(raw) > limit:
            raise ValueError("file exceeds input budget")
        digest = sha256_bytes(raw)
        col = self.collection(tenant, collection)
        if col.read_only:
            raise ValueError("vector collections are read-only in lexical mode")
        existing = col.find_document(doc_key)
        # Bump the pipeline revision when changing parser, extraction or chunk boundaries.
        from .ocr import available
        pipeline = "pipeline-1"
        if ocr and available():
            pipeline = ["pipeline-3", os.getenv("RAG_OCR_ARABIC_RETRY", "1"),
                        os.getenv("RAG_OCR_IMAGE"), os.getenv("TESSDATA_PREFIX")]
        revision = sha256_bytes(json.dumps([
            pipeline,
            TEXT_FORMAT, name, meta, ocr, os.getenv("RAG_SPACY_MODEL"),
            os.getenv("RAG_OCR"), os.getenv("RAG_OCR_LANGS"), os.getenv("RAG_OCR_DPI"),
            getattr(self.embedder, "fingerprint", None),
        ], sort_keys=True).encode())
        if existing and existing["sha256"] == digest and existing["ingestion_key"] == revision and not force:
            res.status, res.chunks = "unchanged", existing["n_chunks"]
            return res
        try:
            rep = ParseReport(allow_ocr=ocr, max_archive_bytes=self.limits.max_archive_mb * 2**20,
                              max_archive_members=self.limits.max_archive_members)
            title = Path(name).stem
            chunks = []
            for chunk in chunk_blocks(parse(name, raw, rep), title):
                if len(chunks) >= self.limits.max_chunks_per_file:
                    raise ValueError("document chunk budget exceeded")
                chunks.append(chunk)
            del raw
            res.pages, res.pages_without_text, res.skipped = rep.pages, rep.pages_without_text, rep.skipped
            res.pages_ocr = rep.pages_ocr
            if rep.pages_ocr:                  # so the caller can find these and replace them with
                meta = {**(meta or {}), "ocr": "tesseract", "ocr_pages": rep.pages_ocr}  # olmOCR text
            if not chunks:
                res.status = "empty"           # e.g. scanned PDF: send it through OCR first
                return res
            vecs, keys = self._document_vectors(col, chunks, force, res)
            ents, aliases = [], []
            for i in range(0, len(chunks), 64):
                part = chunks[i:i + 64]
                texts = [c.context + "\n" + c.text for c in part]
                ents.extend(self.extractor.extract_many(texts))
                for t in texts:
                    aliases.extend(extract_aliases(t))
                    aliases.extend(extract_bilingual_aliases(t))
            self._link_bare_names(col, chunks, ents)
            col.add_document(doc_key, name, digest, rep.pages, rep.pages_without_text, chunks, vecs, ents, meta,
                             aliases=aliases, embedding_keys=keys, ingestion_key=revision)
            res.chunks = len(chunks)
            res.entities = len({e.key for c in ents for e in c})
        except Exception as e:  # noqa: BLE001 - report per-file failure, keep serving
            res.status, res.error = "error", f"{type(e).__name__}: {e}"
        finally:
            gc.collect()
            res.seconds = round(time.time() - t0, 3)
        return res

    @staticmethod
    def _link_bare_names(col: Collection, chunks: list, ents: list) -> None:
        """Arabic has no capitals: a name written without a title ("وقع أحمد بوزيان") is only
        found because the same name was introduced with one (here or in an earlier document)."""
        cand: dict[int, list[str]] = {}
        for i, ch in enumerate(chunks):
            if any(is_arabic(w) for w in ch.text.split()[:400]):
                cand[i] = name_ngram_keys(ch.text, max_n=3, concept_n=5)
        if not cand:
            return
        local = {e.key: e for c in ents for e in c if e.type in ("nom", "per", "org")}
        wanted = {k for ks in cand.values() for k in ks if k.startswith(("name:", "concept:"))}
        known = {k: Entity(k, lab, typ) for _, lab, typ, _, k in col.entities_by_keys(wanted)
                 if typ in ("nom", "per", "org")}
        known.update({k: e for k, e in local.items() if k in wanted})
        for i, ks in cand.items():
            for k in ks:
                e = known.get(k)
                if e is not None and e not in ents[i]:
                    ents[i][e] += 1
                    xk = translit_key(e.label) if e.type != "org" and k.startswith("name:") else None
                    if xk:
                        ents[i][Entity(xk, e.label, e.type)] += 1

    def overview(self, tenant: str, collection: str, topics: int | None = None) -> dict:
        """Main topics of a collection (cached until the collection changes)."""
        col = self.collection(tenant, collection, create=False)
        if col is None:
            return {"error": "collection not found", "topics": []}
        return col.overview(topics)

    # ------------------------------------------------------------ query
    def query(self, tenant: str, collection: str, query: str, opts: QueryOptions | None = None) -> dict:
        opts = opts or QueryOptions(mode=self.default_mode)
        if opts.mode not in ("bm25", "graph", "lexical_graph", "hybrid", "dense"):
            raise ValueError("invalid retrieval mode")
        if not 0 <= opts.answer_boost <= 1:
            raise ValueError("answer_boost must be between 0 and 1")
        if self.embedder is None and opts.mode not in ("bm25", "lexical_graph"):
            raise ValueError("lexical-only engine supports bm25 and lexical_graph")
        if not 1 <= opts.top_k <= self.limits.max_candidates:
            raise ValueError("top_k outside candidate budget")
        opts = replace(opts, max_context_chars=min(opts.max_context_chars, self.limits.max_context_chars),
                       bridge_max_candidates=min(opts.bridge_max_candidates, self.limits.max_candidates))
        deadline = time.monotonic() + self.limits.query_timeout_ms / 1000

        def check_budget():
            if self.limits.query_timeout_ms and time.monotonic() >= deadline:
                raise TimeoutError("query budget exceeded")
        if opts.docset_intent and _DOCSET.search(query):
            opts = replace(opts, max_per_doc=1, w_entity=max(opts.w_entity, opts.docset_w_entity))
        t0 = time.time()
        if opts.verify:
            from .verification import abstain, verify
        col = self.collection(tenant, collection, create=False)
        if col is None:
            return {"query": query, "mode": opts.mode, "chunks": [], "entities": [], "context": "", "context_ranks": [],
                    **({"verification": abstain("collection_not_found")} if opts.verify else {}),
                    "took_ms": 0, "error": "collection not found"}
        if self.limits.query_cache_kb:
            key = hashlib.sha256(repr((query, opts, self.limits)).encode()).digest()
            revision, cached = col.cached_query(key)
            if cached is not None:
                check_budget()
                cached.update(cache_hit=True, took_ms=round((time.time() - t0) * 1000, 2))
                return cached
        C = max(opts.candidates, opts.top_k)
        allowed = None
        if opts.files:                     # filter: search wider, then keep only the matching files
            pats = [p.lower() for p in opts.files]
            allowed = {d["doc_key"] for d in col.documents()
                       if any(fnmatch.fnmatch(d["name"].lower(), p) or fnmatch.fnmatch(d["doc_key"].lower(), p)
                              for p in pats)}
            C = max(C, 400)
        C = min(C, self.limits.max_candidates)
        check_budget()
        lists: dict[str, list[tuple[int, float]]] = {}      # name -> [(chunk_id, score)], higher = better

        qv = None
        if opts.mode in ("graph", "hybrid", "dense"):
            import numpy as np
            from .embed import to_int8
            qv = to_int8(self.embedder.embed_query(query))[0]
            lists["dense"] = [(cid, 1.0 - d) for cid, d in col.search_vec(qv, C)]
        check_budget()
        if opts.mode in ("graph", "lexical_graph", "hybrid", "bm25"):
            fix = None
            if opts.typo_tolerance:
                # a correction must be confirmed by the vector search, which is robust to typos
                fix = self._spelling(col, query, [c for c, _ in (lists.get("dense") or [])[:20]])
            fq = fts_query(query, skip=self._weightless_terms(col, query), extra=fix)
            lists["bm25"] = [(cid, -s) for cid, s in col.search_bm25(fq, C)] if fq else []
        own_top = lists["bm25"][0][1] if lists.get("bm25") else None   # raw BM25, before any merge
        alts = [a for a in opts.alt_queries if a and a.strip() and a != query][:4]
        alt_conf = 0.0                         # best keyword confidence among the alt queries
        if alts:                               # merge each signal over the variants (normalised max)
            merged = _normalise(lists, opts.fusion)
            for a in alts:
                check_budget()
                more: dict[str, list[tuple[int, float]]] = {}
                if "bm25" in lists:
                    fa = fts_query(a)
                    more["bm25"] = [(cid, -s) for cid, s in col.search_bm25(fa, C)] if fa else []
                    if more["bm25"] and opts.bm25_confidence > 0:
                        alt_conf = max(alt_conf, self._lexical_confidence(
                            col, a, more["bm25"][0][1], opts.bm25_confidence))
                if "dense" in lists and opts.alt_dense:
                    va = to_int8(self.embedder.embed_query(a))[0]
                    more["dense"] = [(cid, 1.0 - d) for cid, d in col.search_vec(va, C)]
                # a translation into language L is evidence for text written in L; for text in the
                # question's own language the question itself is the better evidence
                alang = detect_lang(a) if opts.alt_own_language else None
                qlang0 = detect_lang(query) if alang else None
                keep = None
                if alang and alang != qlang0:
                    ids = {cid for lst in more.values() for cid, _ in lst}
                    langs = col.chunk_langs(list(ids))
                    keep = {cid for cid in ids if langs.get(cid) in (alang, "mixed")}
                for name, d in _normalise(more, opts.fusion).items():
                    tgt = merged.setdefault(name, {})
                    for cid, v in d.items():
                        if keep is None or cid in keep:
                            tgt[cid] = max(tgt.get(cid, 0.0), opts.alt_weight * v)
            for name, d in merged.items():
                lists[name] = sorted(d.items(), key=lambda kv: -kv[1])[:min(C * 2, self.limits.max_candidates)]
        # chunks in another language than the question cannot share its words: absent keyword
        # evidence is not negative evidence there, so they get a share of their dense score instead
        qlang = detect_lang(query) if opts.cross_lang > 0 and lists.get("dense") and opts.mode != "dense" else None
        if qlang:
            # prior that the answer is in another language: the collection's share of such chunks
            # (2 Arabic chunks among 340 French ones should not pull Arabic text into French answers)
            counts = col.lang_counts()
            total = sum(counts.values()) or 1
            prior = min(1.0, sum(n for lg, n in counts.items() if lg not in (qlang, "mixed", "?")) / total / 0.2)
            langs = col.chunk_langs([cid for cid, _ in lists["dense"]])
            dn = _normalise({"dense": lists["dense"]}, "score")["dense"]
            other = [(cid, opts.cross_lang * prior * dn[cid]) for cid, _ in lists["dense"]
                     if langs.get(cid, qlang) not in (qlang, "mixed") and dn.get(cid, 0) > 0]
            if other:
                lists["xlang"] = other

        weights = {"bm25": opts.w_bm25, "dense": opts.w_dense, "graph": opts.w_graph, "bridge": opts.w_bridge,
                   "entity": opts.w_entity, "xlang": opts.w_bm25}
        if opts.bm25_confidence > 0 and lists.get("bm25") and opts.mode != "bm25":
            own = self._lexical_confidence(col, query, own_top, opts.bm25_confidence) if own_top else 0.0
            weights["bm25"] *= max(own, alt_conf)  # an alt in the documents' language can vouch for it
        if alts and lists.get("xlang") and lists.get("bm25") and opts.fusion == "score" and weights["xlang"] > 0:
            # xlang stands in for keyword evidence a chunk cannot have. An alt query in the chunk's
            # language gives it real keyword evidence: keep the larger of the two, not the sum.
            # (Without alts the sum is kept: shared names/numbers + xlang helped on the ML dev set.)
            bn = _normalise({"bm25": lists["bm25"]}, "score")["bm25"]
            r = weights["bm25"] / weights["xlang"]
            lists["xlang"] = [(cid, v - r * bn.get(cid, 0.0)) for cid, v in lists["xlang"]
                              if v > r * bn.get(cid, 0.0)]
        hybrid = _fuse(lists, weights, opts.fusion)
        matched_entities: list[dict] = []
        confident_hop2: list[int] = []
        bridge_info: list[dict] = []
        links = {} if opts.verify and opts.adaptive and allowed is None and not alts else None

        check_budget()
        if opts.mode in ("graph", "lexical_graph"):
            import numpy as np
            self.check_graph_budget(col)
            g = col.graph()
            if g is not None and g[0].n_chunks > 0:
                graph, chunk_ids, entity_ids = g
                top = sorted(hybrid.items(), key=lambda kv: -kv[1])[:opts.ppr_seeds]
                seeds_c = {p: sc for (cid, sc), p in zip(top, col.chunk_positions([c for c, _ in top]))
                           if p >= 0}
                seeds_e, matched_entities, q_keys = self._query_entities(col, query, entity_ids)
                if opts.w_entity > 0:
                    ent = self._entity_list(col, matched_entities, graph.n_chunks, opts)
                    if ent:
                        lists["entity"] = ent[:self.limits.max_candidates]
                if seeds_c or seeds_e:
                    share = opts.entity_seed_share if seeds_e else 0.0
                    sc_total = sum(seeds_c.values()) or 1.0
                    se_total = sum(seeds_e.values()) or 1.0
                    sc_n = {k: (1 - share) * v / sc_total for k, v in seeds_c.items()}
                    se_n = {k: share * v / se_total for k, v in seeds_e.items()}
                    scores = graph.ppr(sc_n, se_n, alpha=opts.ppr_alpha)
                    k = min(C, int((scores > 0).sum()))
                    if k:
                        best = np.argpartition(-scores, k - 1)[:k]
                        best = best[np.argsort(-scores[best])]
                        lists["graph"] = [(int(chunk_ids[i]), float(scores[i])) for i in best]
                if opts.w_bridge > 0 or opts.bridge_slot:
                    br, bridge_info = self._bridge(col, query, qv, lists.get("dense"), hybrid, q_keys, graph,
                                                   chunk_ids, opts, C, alts if opts.alt_bridge else None, links)
                    if br:
                        lists["bridge"] = [(cid, sc) for cid, sc, _ in br]
                        if opts.bridge_slot and opts.top_k >= 3:     # never displace most of a tiny top-k
                            confident_hop2 = [cid for cid, _, confident in br[:opts.bridge_slot_pool] if confident]

        check_budget()
        final = _fuse(lists, weights, opts.fusion)
        adaptive = opts.adaptive and opts.mode != "dense" and not (_DOCSET.search(query) or _GLOBAL.search(query))
        if adaptive and self.limits.max_rerank_chunks:
            from .focus import supplement
            extra = supplement(query, col, min(C, self.limits.max_rerank_chunks), check_budget)
            peak = max(final.values(), default=1.)
            for pos, cid in enumerate(extra):
                final[cid] = max(final.get(cid, 0.), peak * .65 / (1 + .07 * pos))
        ranks = {name: {cid: r for r, (cid, _) in enumerate(lst)} for name, lst in lists.items()}
        ordered = [cid for cid, _ in sorted(final.items(), key=lambda kv: -kv[1])]
        pool = ordered[: opts.top_k * 4 + 20] if allowed is None else ordered
        rows = col.get_chunks(pool)
        if opts.answer_boost > 0 and opts.mode in ("hybrid", "graph", "lexical_graph"):
            from .adaptive import _DURATION_QUERY, _DURATION_VALUE
            want = answer_types(query)
            duration = _DURATION_QUERY.search(query)
            types = col.chunk_entity_types(pool) if want and not duration else {}
            for cid in pool:
                if cid not in rows:
                    continue
                matches = _DURATION_VALUE.search(rows[cid].text) if duration else want.intersection(types.get(cid, ()))
                if matches:
                    final[cid] *= 1 + opts.answer_boost
            pool.sort(key=lambda cid: -final[cid])
        evidence = {}
        if adaptive:
            from .adaptive import rerank
            shortlist = [cid for cid in pool if cid in rows and
                         (allowed is None or rows[cid].doc_key in allowed)]
            shortlist = shortlist[:min(self.limits.max_rerank_chunks, self.limits.max_candidates)]
            if shortlist:
                evidence = rerank(query, shortlist, rows, final, col, check_budget, opts.answer_boost == 0, ranks)
                pool.sort(key=lambda cid: -final[cid])
        if confident_hop2:
            rows.update(col.get_chunks([c for c in confident_hop2 if c not in rows]))
        top_ids, per_doc = [], {}
        for cid in pool:                       # diversity: at most max_per_doc chunks per document
            r = rows.get(cid)
            if r is None or (allowed is not None and r.doc_key not in allowed):
                continue
            if opts.max_per_doc and per_doc.get(r.doc_key, 0) >= opts.max_per_doc:
                continue
            per_doc[r.doc_key] = per_doc.get(r.doc_key, 0) + 1
            top_ids.append(cid)
            if len(top_ids) >= opts.top_k:
                break
        if confident_hop2:
            top_ids = _reserve_bridge(top_ids, confident_hop2, rows, allowed, opts)
            if top_ids:
                final.setdefault(top_ids[-1], 0.0)
        verification = None
        windows = {}
        expand = opts.adaptive and opts.mode in ("graph", "hybrid", "lexical_graph") and bool(evidence)
        if expand or opts.verify:
            from .adaptive import distinct_passages, passage_windows
            candidates = list(top_ids)
            limit = min(self.limits.max_rerank_chunks, self.limits.max_candidates, max(12, opts.top_k))
            for cid in pool:
                if len(candidates) >= limit:
                    break
                if cid not in candidates and cid in rows and (allowed is None or rows[cid].doc_key in allowed):
                    candidates.append(cid)
            parts = {}
            linked = None
            if (opts.verify and expand and links is not None and len(top_ids) <= limit
                    and len(rows) <= self.limits.max_rerank_chunks):
                from .table_links import table_contact
                linked = table_contact(query, candidates, rows, check_budget)
            if expand and not linked and len(top_ids) <= limit:
                windows = passage_windows(col, candidates, rows, query, check_budget, opts.verify, parts=parts)
                if not opts.verify:
                    top_ids = distinct_passages(candidates, rows, windows, parts, opts)
                    if not opts.answer_boost:
                        from .adaptive import rank_windows
                        top_ids = rank_windows(query, top_ids, rows, final, evidence, ranks, check_budget)
        if opts.verify:
            if len(top_ids) > self.limits.max_rerank_chunks:
                top_ids, verification = [], abstain("verification_limit")
            elif linked:
                top_ids, verification = linked
            else:
                leads = col.document_leads(list(dict.fromkeys(rows[i].doc_key for i in candidates)))
                accepted, verification = verify(query, candidates, rows, check_budget, ranks, leads, links)
                top_ids = distinct_passages(accepted, rows, windows, parts, opts, verification.get("sources"))
            # Do not send unexamined entity, bridge or overview text to an agent.
            matched_entities, bridge_info = [], []
        sources = verification.pop("sources", {}) if verification else {}
        ents_by_chunk = col.chunk_entities(top_ids)
        out_chunks, ctx_parts, context_ranks = [], [], []
        budget = max(0, opts.max_context_chars)
        overview = None
        if (not opts.verify and opts.mode != "lexical_graph" and self.embedder is not None
                and allowed is None and opts.global_intent and _GLOBAL.search(query)):
            from .overview import overview_context
            overview = self.overview(tenant, collection)
            ctx_parts.append(overview_context(overview)[:budget])
        blocks, anchors = [], {}
        for n, cid in enumerate(top_ids, 1):
            r = rows[cid]
            pages = _pages(r.page_start, r.page_end)
            out_chunks.append({
                "rank": n, "chunk_id": cid, "doc_key": r.doc_key, "doc_name": r.doc_name, "pages": pages,
                "section": r.context, "kind": r.kind, "text": r.text, "score": round(final[cid], 5),
                "signals": {k: (v[cid] + 1 if cid in v else None) for k, v in ranks.items()},
                **({"evidence": evidence[cid]} if cid in evidence else {}),
                **({"window_ids": windows[cid]} if cid in windows else {}),
                **({"support": sources[cid]} if cid in sources else {}),
                "entities": [lab for lab, _ in ents_by_chunk.get(cid, [])[:12]],
            })
            head = f"[{n}] {r.doc_name}" + (f" — {pages}" if pages else "") + f" — {r.context}"
            block = f"{head}\n{r.text}"
            if cid in sources:
                link = sources[cid]
                if "additional" in link:
                    out_chunks[-1]["text"] = link["contact_line"]
                    # Chunk-level entities may belong to other directory rows.
                    out_chunks[-1]["entities"] = []
                    block = f"{head}\n{link['contact_line']}"
                block += f"\n[{n} via {link['via']}] {link['doc_name']} — chunk {link['chunk_id']}\n{link['text']}"
                for extra in link.get("additional", ()):
                    block += f"\n[{n} via {extra['via']}] {extra['doc_name']} — chunk {extra['chunk_id']}\n{extra['text']}"
            blocks.append(block)
            if not opts.verify and cid in windows:
                anchors[n] = f"{head}\n{parts[cid].text}"
        if opts.compact and not opts.verify and not ctx_parts:
            from .compact import excerpts
            blocks = excerpts(query, out_chunks, min(budget, 2800), check_budget,
                              {i: parts[cid].text for i, cid in enumerate(top_ids, 1) if cid in windows})
            anchors = {}
        context_ranks = _pack_context(ctx_parts, blocks, anchors, budget, opts.verify, out_chunks)
        if allowed is not None:
            # These diagnostics were computed over the entire collection.
            matched_entities, bridge_info = [], []
        calibration = None
        if (out_chunks and opts.mode in ("graph", "hybrid") and self.limits.max_rerank_chunks >= 40
                and opts == QueryOptions(mode=opts.mode, adaptive=True, verify=opts.verify, compact=opts.compact)):
            from .calibration import estimate
            calibration = estimate(out_chunks[0]["signals"], opts.mode, opts.verify,
                                   getattr(self.embedder, "fingerprint", None))
        check_budget()
        result = {"query": query, "mode": opts.mode, "chunks": out_chunks,
                "context_ranks": context_ranks,
                **({"calibration": calibration} if calibration else {}),
                **({"verification": verification} if opts.verify else {}),
                **({"overview": overview["topics"]} if overview else {}),
                "entities": [{k: v for k, v in m.items() if k != "id"} for m in matched_entities],
                # entities linked to the question by the best-matching lines: an LLM agent can
                # follow them with a second query when one retrieval round is not enough
                "bridges": bridge_info,
                "context": "\n\n".join(ctx_parts), "took_ms": round((time.time() - t0) * 1000, 1)}
        if self.limits.query_cache_kb:
            result["cache_hit"] = False
            col.cache_query(key, revision, result, self.limits.query_cache_kb * 1024)
            check_budget()
        return result

    def check_graph_budget(self, col: Collection):
        if self.limits.max_graph_nodes and col.node_count() > self.limits.max_graph_nodes:
            raise ValueError("graph node budget exceeded. Select hybrid or bm25")

    def _query_entities(self, col: Collection, query: str, entity_ids: np.ndarray):
        """Exact normalised-key matches (weight 1) + fuzzy label matches (weight <= 0.5)."""
        seeds: dict[int, float] = {}
        matched: list[dict] = []
        exact_keys = [e.key for e in self.extractor.extract(query)]
        # codes typed in lowercase ("ex-007", "inv-1295"): codes are recognised by their capitals
        up = _CODE_TOKEN.sub(lambda m: m.group(0).upper(), query)
        if up != query:
            exact_keys += [e.key for e in self.extractor.extract(up)
                           if e.type in ("reference", "norme", "sigle") and e.key not in exact_keys]
        exact = col.entities_by_keys(exact_keys)
        seen_ids = {r[0] for r in exact}
        # names written bare or lowercase ("هاتف أحمد بوزيان", "ahmed bouziane"): look the spans up
        exact += [r for r in col.entities_by_keys(name_ngram_keys(query, concept_n=6))
                  if r[2] in ("nom", "per", "org") and r[0] not in seen_ids]
        keys: set[str] = set(exact_keys)
        for (eid, label, typ, df, key), p in zip(exact, col.entity_positions([r[0] for r in exact])):
            keys.add(key)
            if p >= 0:
                seeds[p] = seeds.get(p, 0) + 1.0
                matched.append({"id": eid, "label": label, "type": typ, "match": "exact", "df": df})
        fq = fts_query(query)
        if fq:
            # fuzzy linking: an entity counts only if most of ITS words are in the query
            # (stops "Nord" in the query from seeding "Hydro Nord", "Banque Atlantique du Nord", ...)
            qtoks = tokens(query)
            qwords = {stem(t) for t in qtoks if not is_stop(t)}
            # words the question writes as proper nouns (capitalised, not the first word)
            proper = {stem(t) for t in qtoks[1:] if t[:1].isupper()}
            cands = []
            for eid, label, typ, df, _, key in col.entities_fuzzy(fq, 40):
                if typ in _EXACT_ONLY_TYPES:      # IDs, amounts, dates... must match exactly
                    continue
                lw = {stem(t) for t in tokens(label)       # initials ("S. Benjelloun") do not count
                      if not is_stop(t) and not t.isdigit() and len(t) > 1}
                if not lw:
                    continue
                if len(lw) == 1 and not (lw & proper):
                    continue                      # one-word labels ("PRIX", "AVIS" headings) only
                                                  # when the question writes them as a proper noun
                cov = len(lw & qwords) / len(lw)
                if cov >= 0.66:
                    cands.append((cov * cov / math.sqrt(max(df, 1)), eid, label, typ, df, key, cov))
            best = sorted(cands, reverse=True)[:6]
            for (w, eid, label, typ, df, key, cov), p in zip(best, col.entity_positions([c[1] for c in best])):
                keys.add(key)
                if p >= 0 and p not in seeds:
                    seeds[p] = 0.5 * w
                    matched.append({"id": eid, "label": label, "type": typ, "df": df,
                                    "match": "full" if cov >= 0.999 else "fuzzy"})
        return seeds, matched, keys

    @staticmethod
    def _weightless_terms(col: Collection, query: str) -> set[str]:
        """Query terms found in more than half of the chunks: FTS5's BM25 idf is 0 for them, but
        scanning their postings costs ~0.5 ms per 1,000 chunks ("2026" in a tender archive)."""
        n = col.chunk_count()
        if n < 2000:
            return set()
        forms = {f for fs in query_word_forms(query) for f in fs}
        return {t for t, df in col.term_doc_freq(forms).items() if df * 2 > n}

    @staticmethod
    def _spelling(col: Collection, query: str, confirm: list[int] | None = None) -> dict[str, list[str]]:
        """Question words found nowhere in the index (typos: "ingenieur" is fine, accents are
        folded, but "ingénieru" is not) get the index terms within 1 edit (2 for stems of 8+
        letters) that share their first two letters, most frequent first.
        Most absent words are not typos, just words the documents do not use ("talks" is not
        "tank"): with `confirm` (the vector search's top chunk ids, which typos barely move), a
        correction is kept only if those chunks contain it. With confirm=None nothing is kept."""
        out: dict[str, list[str]] = {}
        words = [t for t in tokens(query) if len(t) >= 5 and not t.isdigit() and not is_stop(t)]
        if not words or not confirm:
            return out
        forms = {t: query_forms(t) for t in words}
        df = col.term_doc_freq({f for fs in forms.values() for f in fs})
        missing = {t: fs for t, fs in forms.items() if not any(df.get(f) for f in fs)}
        if not missing:
            return out
        # Most absent words have no plausible correction. Only read and stem
        # the dense shortlist when a candidate needs confirmation.
        seen_terms = None

        def confirmed_terms():
            docs = col.get_chunks(confirm)
            return {t for r in docs.values()
                    for t in stem_text(r.context + "\n" + r.text).split()}
        for t, fs in missing.items():
            found: dict[str, int] = {}
            surface = fold(t)
            for f in fs:
                if len(f) < 5:
                    continue
                limit = 2 if len(f) >= 8 else 1
                near = col.vocab_near(f[:2], 5, len(f) + limit)
                if seen_terms is None and len(near) > 16:
                    seen_terms = confirmed_terms()
                for term, n in near:
                    if term in found or (seen_terms is not None and term not in seen_terms):
                        continue
                    # whole stem within the limit, or the stem against the same-length start of
                    # the misspelt word ("execut" ~ "executoin": the typo kept Snowball from stemming)
                    if edit_distance(f, term, limit) <= limit or (
                            len(term) >= 5 and edit_distance(surface[:len(term)], term, 1) <= 1
                            and len(surface) - len(term) <= 4):
                        if seen_terms is None:
                            seen_terms = confirmed_terms()
                        if term in seen_terms:
                            found[term] = n
            if found:
                out[t] = [w for w, _ in sorted(found.items(), key=lambda kv: -kv[1])[:2]]
        return out

    @staticmethod
    def _lexical_confidence(col: Collection, query: str, top_score: float, saturation: float) -> float:
        """Share of the question's attainable idf mass (FTS5 BM25 idf, one form per word) that the
        best BM25 hit scores, divided by `saturation` and capped at 1. A question in another
        language than the documents matches only stray words: its BM25 list is mostly noise."""
        words = query_word_forms(query)
        if not words:
            return 1.0
        n = max(col.chunk_count(), 1)
        dfs = col.term_doc_freq({f for fs in words for f in fs})
        mass = 0.0
        for fs in words:
            mass += max((max(math.log((n - dfs[f] + 0.5) / (dfs[f] + 0.5)), 1e-6) for f in fs if dfs.get(f)),
                        default=0.0)
        if mass <= 0:
            return 1.0
        return float(min(1.0, top_score / (saturation * mass)))

    @staticmethod
    def _entity_list(col: Collection, matched: list[dict], n_chunks: int, opts: QueryOptions):
        """Chunks mentioning an entity the question names exactly, scored by the entities'
        idf. Frequent entities (above the bridge df cap) are not selective and are skipped."""
        max_df = max(opts.entity_min_df_cap, int(opts.entity_max_df * n_chunks))
        idf = {m["id"]: math.log(1 + n_chunks / max(m["df"], 1)) for m in matched
               if m["match"] in ("exact", "full") and m["df"] <= max_df}
        if not idf:
            return []
        owner = col.alias_members(list(idf))     # "SNTR" also finds "Nord Travaux & Réseaux"
        score: dict[int, float] = {}
        seen: set[tuple[int, int]] = set()
        for eid, cid in col.entity_chunks(list(owner)):
            src = owner[eid]
            if (src, cid) not in seen:           # one entity counts once per chunk, under any name
                seen.add((src, cid))
                score[cid] = score.get(cid, 0.0) + idf[src]
        return sorted(score.items(), key=lambda kv: -kv[1])

    def _bridge(self, col: Collection, query: str, qv: np.ndarray | None, dense_list, hybrid: dict[int, float], q_keys: set[str], graph,
                chunk_ids: np.ndarray, opts: QueryOptions, limit: int,
                alts: list[str] | None = None, links=None) -> tuple[list[tuple[int, float, bool]], list[dict]]:
        """Multi-hop list: hop 1 finds bridge entities on the question-matching lines of the
        top hybrid chunks, hop 2 ranks the chunks that mention them (bridge.py).
        Lines are matched by words, so translations of the question (alts) are tried too: an
        English question finds its bridge on a French line through its French translation."""
        variants = [query] + list(alts or [])
        top = sorted(hybrid.items(), key=lambda kv: -kv[1])[:opts.bridge_hop1]
        if not top:
            return [], []
        hi = top[0][1] or 1.0
        rows1 = col.get_chunks([c for c, _ in top])
        idf = idf_table(col, set().union(*(content_stems(v) | number_terms(v) for v in variants)))
        top_rows = [(rows1[c], s / hi) for c, s in top if c in rows1]
        want = set().union(*(answer_types(v) for v in variants))
        signature = None
        if any(_SIGNED.search(v) for v in variants):
            # "who signed X": X's signature block ends X's document, often past the top chunks
            doc_w: dict[str, float] = {}
            for r, w in top_rows:
                doc_w[r.doc_key] = max(doc_w.get(r.doc_key, 0.0), w)
            firsts = {}
            for r, w in top_rows:
                firsts.setdefault(r.doc_key, r.id)
            tails = col.doc_tails(list(firsts.values())[:opts.bridge_sign_docs], 2)
            last = {ids[0] for ids in tails.values() if ids}
            have = {r.id for r, _ in top_rows}
            extra = col.get_chunks([c for ids in tails.values() for c in ids if c not in have])
            top_rows += [(r, doc_w.get(r.doc_key, 0.0)) for r in extra.values()]
            signature = {r.id: signature_lines(r, r.id in last) for r, _ in top_rows}
        bridges: dict[str, tuple[float, frozenset, int]] = {}
        origins = {} if links is not None else None
        for vi, v in enumerate(variants):
            for k, (w, used) in find_bridges(v, q_keys, top_rows, idf, signature=signature, sources=origins).items():
                if w > bridges.get(k, (0.0,))[0]:
                    bridges[k] = (w, used, vi)
        if not bridges:
            return [], []
        ents = [r for r in col.entities_by_keys(bridges) if r[3] <= opts.bridge_max_df]
        ents.sort(key=lambda r: -bridges[r[4]][0])           # strongest bridges claim candidates first
        best_by_label: dict[str, dict] = {}       # "Salma Benjelloun" + "S. Benjelloun" keys share a label
        for r in ents:
            w = round(bridges[r[4]][0], 3)
            if w > best_by_label.get(r[1], {}).get("weight", -1):
                best_by_label[r[1]] = {"label": r[1], "type": r[2], "weight": w}
        info = sorted(best_by_label.values(), key=lambda d: -d["weight"])
        cand: dict[int, tuple[float, frozenset, int, set]] = {}
        for (eid, label, _, _, key), p in zip(ents, col.entity_positions([r[0] for r in ents])):
            if p < 0:
                continue
            w, used, vi = bridges[key]
            for cpos in graph.ec.indices[graph.ec.indptr[p]:graph.ec.indptr[p + 1]]:
                cid = int(chunk_ids[cpos])
                if cid in cand or len(cand) < opts.bridge_max_candidates:
                    old = cand.get(cid)
                    if old is None or w > old[0]:
                        cand[cid] = (w, used, vi, {label})
                    elif w == old[0]:
                        old[3].add(label)         # "Sophie Garnier" / "S. Garnier": the same bridge
        if not cand:
            return [], info
        cids = list(cand)
        dense = None
        if qv is not None and dense_list:
            import numpy as np
            # similarity on the scale of this query's dense list: 1 = best chunk, 0 = rank C
            hi_d, lo_d = dense_list[0][1], dense_list[-1][1]
            q = qv.astype(np.float32)
            q /= np.linalg.norm(q) or 1.0
            dense = {}
            for cid, v in col.vectors(cids).items():
                v = v.astype(np.float32)
                cos = float(v @ q / (np.linalg.norm(v) or 1.0))
                dense[cid] = min(1.0, max(0.0, (cos - lo_d) / (hi_d - lo_d))) if hi_d > lo_d else 0.0
        rows2, types2 = col.get_chunks(cids), col.chunk_entity_types(cids)
        best: dict[int, tuple[int, float, bool]] = {}
        for vi, v in enumerate(variants):
            # a variant scores the candidates its own hop 1 found (the stems it used are its own)
            sub = {c: (w, used, tuple(lb)) for c, (w, used, src, lb) in cand.items() if src == vi}
            for cid, sc, conf in rank_hop2(v, sub, rows2, types2, idf, want, q_keys, dense):
                if sc > best.get(cid, (0, -1.0))[1]:
                    best[cid] = (cid, sc, conf)
        ranked = sorted(best.values(), key=lambda t: -t[1])
        if links is not None:
            for cid, _, confident in ranked[:3]:
                if confident:
                    # A directory chunk may mention several people. Consider
                    # each source separately and bind it to a single row.
                    links[cid] = []
                    seen = set()
                    for _, _, _, _, key in ents:
                        source, label = origins[key]
                        if (source.id, label) not in seen:
                            links[cid].append((source, label, bridges[key][1]))
                            seen.add((source.id, label))
        return ranked[:limit], info


_SIGNED = re.compile(r"\bsign|وق[ّ]?ع|الموقع|توقيع|أمضى|امضى", re.I)    # "who signed ...?"
_CODE_TOKEN = re.compile(r"(?<!\S)[^\s]*\d[^\s]*")   # a token holding a digit
_MAX_NORMALISED = {"entity"}
_ABSOLUTE = {"xlang"}                  # already on a 0..1 scale: used as is           # lists scaled by their max instead of min-max

# a question about the whole collection
_GLOBAL = re.compile(r"\b(?:main|key|principal|major)\s+(?:topics?|themes?|subjects?|points?)\b|"
                     r"\bwhat\b[^?]{0,40}\b(?:about|cover)\b|\bsummar|\boverview\b|"
                     r"\br[ée]sum|\bth[èe]mes?\b|\bsujets?\s+principaux\b|de quoi (?:parle|traite)|"
                     r"\bvue d'ensemble\b|المواضيع|الموضوعات|ملخص|لخص|نظرة عامة|عم تتحدث", re.I)

# a question that asks for the documents themselves (French, English, Arabic)
_DOCSET = re.compile(r"\b(?:quel(?:le)?s|tous les|toutes les|liste[rz]?|which|what|list|all|every)\b[^?.\n]{0,40}?"
                     r"\b(?:documents?|fichiers?|pi[eè]ces|files?|papers?)\b|"
                     r"(?:الوثائق|المستندات|الملفات|وثائق|مستندات|ملفات)", re.I)


def _pack_context(context, blocks, anchors, budget, verified, chunks):
    """Make room for complete citations before spending space on nearby text."""
    remaining = budget - sum(len(s) for s in context)
    ranks = []
    # Only compress when it lets all ranked evidence fit. Keep the first
    # result intact and never split a checked source from its supporting text.
    if anchors and not verified:
        excess = sum(map(len, blocks)) + 2 * (len(blocks) - 1 + bool(context)) - remaining
        shrink = []
        for rank in sorted(anchors, reverse=True):
            if excess <= 0 or rank == 1:
                break
            excess -= len(blocks[rank-1]) - len(anchors[rank])
            shrink.append(rank)
        if excess <= 0:
            for rank in shrink:
                blocks[rank-1] = anchors[rank]
                chunks[rank-1]["context_anchor_only"] = True
    for rank, block in enumerate(blocks, 1):
        if not block:
            continue
        space = remaining - (2 if context else 0)
        if space <= 0:
            break
        if len(block) > space:
            if rank in anchors and not verified and len(anchors[rank]) <= space:
                block = anchors[rank]
                chunks[rank-1]["context_anchor_only"] = True
            elif context or verified:
                continue
            else:
                chunks[rank-1]["context_truncated"] = True
        context.append(block[:space])
        ranks.append(rank)
        remaining = space - len(context[-1])
    return ranks


def _reserve_bridge(top_ids, candidates, rows, allowed, opts):
    """Apply the same file and diversity limits after freeing the last slot."""
    head = top_ids[:opts.top_k - 1]
    for cid in candidates:
        if cid in head or cid not in rows:
            continue
        key = rows[cid].doc_key
        if allowed is not None and key not in allowed:
            continue
        if opts.max_per_doc and sum(rows[i].doc_key == key for i in head) >= opts.max_per_doc:
            continue
        return head + [cid]
    return top_ids


def _normalise(lists: dict[str, list[tuple[int, float]]], method: str) -> dict[str, dict[int, float]]:
    """Per-list scores in 0..1: min-max ('score'; lists in _MAX_NORMALISED are scaled by their
    max) or reciprocal rank ('rrf')."""
    out: dict[str, dict[int, float]] = {}
    for name, lst in lists.items():
        if not lst:
            continue
        d: dict[int, float] = {}
        if name in _ABSOLUTE:
            out[name] = {cid: s for cid, s in lst}
            continue
        if method == "rrf":
            for r, (cid, _) in enumerate(lst):
                d[cid] = d.get(cid, 0.0) + 1.0 / (RRF_K + r + 1)
            out[name] = d
            continue
        vals = [s for _, s in lst]
        hi, lo = max(vals), min(vals)
        if name in _MAX_NORMALISED:            # every entry is a real mention: the weakest is not 0
            lo = 0.0 if hi > 0 else lo
        span = hi - lo
        for cid, s in lst:
            d[cid] = (s - lo) / span if span > 1e-12 else 1.0
        out[name] = d
    return out


def _fuse(lists: dict[str, list[tuple[int, float]]], weights: dict[str, float], method: str) -> dict[int, float]:
    """'score': weighted sum of per-list min-max normalised scores (keeps the margin of a
    dominant hit, e.g. an exact ID match in BM25); 'rrf': reciprocal rank fusion."""
    out: dict[int, float] = {}
    for name, d in _normalise(lists, method).items():
        w = weights.get(name, 1.0)
        for cid, n in d.items():
            out[cid] = out.get(cid, 0.0) + w * n
    return out


def _pages(a, b) -> str:
    if a is None:
        return ""
    return f"p. {a}" if a == b or b is None else f"p. {a}-{b}"


def default_engine(data_dir: str | Path | None = None, *, lexical_only: bool | None = None,
                   limits: ResourceLimits | None = None) -> RagEngine:
    from .paths import data_dir as _default_data_dir
    data_dir = data_dir or _default_data_dir()
    if lexical_only is None:
        lexical_only = os.getenv("RAG_LEXICAL_ONLY", "0") == "1"
    embedder = None
    if not lexical_only:
        from .embed import load_default_embedder
        embedder = load_default_embedder()
    return RagEngine(data_dir, embedder,
                     EntityExtractor(spacy_model="" if lexical_only else None),
                     max_open_collections=int(os.getenv("RAG_MAX_OPEN_COLLECTIONS", "16")),
                     limits=limits or ResourceLimits.from_env())
