"""Ingestion and retrieval over collections.

Retrieval ("graph" mode, the default):
  1. BM25 (FTS5, stemmed French)  -> top C chunks
  2. dense (sqlite-vec int8)      -> top C chunks
  3. hybrid = RRF(1, 2)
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
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .bridge import answer_types, content_stems, find_bridges, idf_table, number_terms, rank_hop2, signature_lines
from .chunking import chunk_blocks
from .embed import OnnxEmbedder, to_int8
from .extract import Entity, EntityExtractor, extract_aliases, extract_bilingual_aliases, name_ngram_keys, translit_key
from .overview import build_overview, overview_context
from .parsing import SUPPORTED, ParseReport, parse
from .store import Collection, sha256_bytes
from .text import detect_lang, edit_distance, fold, fts_query, is_arabic, is_stop, query_forms, query_word_forms, stem, stem_text, tokens

_NAME_OK = re.compile(r"^(?!\.+$)[A-Za-z0-9_.\-]{1,64}$")     # not "." or ".." (path escape)
RRF_K = 60
_EXACT_ONLY_TYPES = {"reference", "montant", "date", "telephone", "email", "url", "iban"}


@dataclass
class QueryOptions:
    top_k: int = 5
    mode: str = "graph"                 # graph | hybrid | bm25 | dense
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


class RagEngine:
    def __init__(self, data_dir: str | Path, embedder: OnnxEmbedder, extractor: EntityExtractor | None = None,
                 max_open_collections: int = 16):
        self.data_dir = Path(data_dir)
        self.embedder = embedder
        self.extractor = extractor or EntityExtractor()
        self._open: OrderedDict[tuple[str, str], Collection] = OrderedDict()
        self._lock = threading.Lock()
        self.max_open = max_open_collections

    # ------------------------------------------------------------ collections
    def collection(self, tenant: str, name: str, create: bool = True) -> Collection | None:
        for v in (tenant, name):
            if not _NAME_OK.match(v):
                raise ValueError(f"invalid tenant/collection name: {v!r}")
        key = (tenant, name)
        with self._lock:
            if key in self._open:
                self._open.move_to_end(key)
                return self._open[key]
            folder = self.data_dir / tenant / name
            if not create and not (folder / "index.sqlite").exists():
                return None
            col = Collection(folder, self.embedder.dim, self.embedder.name)
            self._open[key] = col
            while len(self._open) > self.max_open:
                _, old = self._open.popitem(last=False)
                old.close()
            return col

    def list_collections(self, tenant: str) -> list[str]:
        d = self.data_dir / tenant
        return sorted(p.parent.name for p in d.glob("*/index.sqlite")) if d.exists() else []

    def drop_collection(self, tenant: str, name: str) -> bool:
        import shutil

        with self._lock:
            col = self._open.pop((tenant, name), None)
            if col:
                col.close()
        folder = self.data_dir / tenant / name
        if folder.exists():
            shutil.rmtree(folder)
            return True
        return False

    # ------------------------------------------------------------ ingest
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
        raw = data.read_bytes() if isinstance(data, Path) else data
        digest = sha256_bytes(raw)
        col = self.collection(tenant, collection)
        existing = col.find_document(doc_key)
        if existing and existing["sha256"] == digest and not force:
            res.status, res.chunks = "unchanged", existing["n_chunks"]
            return res
        try:
            rep = ParseReport(allow_ocr=ocr)
            title = Path(name).stem
            chunks = list(chunk_blocks(parse(name, raw, rep), title))
            del raw
            res.pages, res.pages_without_text, res.skipped = rep.pages, rep.pages_without_text, rep.skipped
            res.pages_ocr = rep.pages_ocr
            if rep.pages_ocr:                  # so the caller can find these and replace them with
                meta = {**(meta or {}), "ocr": "tesseract", "ocr_pages": rep.pages_ocr}  # olmOCR text
            if not chunks:
                res.status = "empty"           # e.g. scanned PDF: send it through OCR first
                return res
            vecs = np.zeros((len(chunks), self.embedder.dim), dtype=np.int8)
            ents, aliases = [], []
            B = 64                              # embed + extract in slices: bounded peak RAM
            for i in range(0, len(chunks), B):
                part = chunks[i:i + B]
                vecs[i:i + B] = to_int8(self.embedder.embed_documents([c.embed_text() for c in part]))
                texts = [c.context + "\n" + c.text for c in part]
                ents.extend(self.extractor.extract_many(texts))
                for t in texts:
                    aliases.extend(extract_aliases(t))
                    aliases.extend(extract_bilingual_aliases(t))
            self._link_bare_names(col, chunks, ents)
            col.add_document(doc_key, name, digest, rep.pages, rep.pages_without_text, chunks, vecs, ents, meta,
                             aliases=aliases)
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
        key = (tenant, collection, col.data_version(), topics)
        cache = self.__dict__.setdefault("_overviews", {})
        if key not in cache:
            for k in [k for k in cache if k[:2] == key[:2]]:
                del cache[k]
            cache[key] = build_overview(col, topics)
        return cache[key]

    # ------------------------------------------------------------ query
    def query(self, tenant: str, collection: str, query: str, opts: QueryOptions | None = None) -> dict:
        opts = opts or QueryOptions()
        if opts.docset_intent and _DOCSET.search(query):
            opts = replace(opts, max_per_doc=1, w_entity=max(opts.w_entity, opts.docset_w_entity))
        t0 = time.time()
        col = self.collection(tenant, collection, create=False)
        if col is None:
            return {"query": query, "mode": opts.mode, "chunks": [], "entities": [], "context": "",
                    "took_ms": 0, "error": "collection not found"}
        C = max(opts.candidates, opts.top_k)
        allowed = None
        if opts.files:                     # filter: search wider, then keep only the matching files
            pats = [p.lower() for p in opts.files]
            allowed = {d["doc_key"] for d in col.documents()
                       if any(fnmatch.fnmatch(d["name"].lower(), p) or fnmatch.fnmatch(d["doc_key"].lower(), p)
                              for p in pats)}
            C = max(C, 400)
        lists: dict[str, list[tuple[int, float]]] = {}      # name -> [(chunk_id, score)], higher = better

        qv = None
        if opts.mode in ("graph", "hybrid", "dense"):
            qv = to_int8(self.embedder.embed_query(query))[0]
            lists["dense"] = [(cid, 1.0 - d) for cid, d in col.search_vec(qv, C)]
        if opts.mode in ("graph", "hybrid", "bm25"):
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
                lists[name] = sorted(d.items(), key=lambda kv: -kv[1])[:C * 2]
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

        if opts.mode == "graph":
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
                        lists["entity"] = ent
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
                                                   chunk_ids, opts, C, alts if opts.alt_bridge else None)
                    if br:
                        lists["bridge"] = [(cid, sc) for cid, sc, _ in br]
                        if opts.bridge_slot and opts.top_k >= 3:     # never displace most of a tiny top-k
                            confident_hop2 = [cid for cid, _, confident in br[:opts.bridge_slot_pool] if confident]

        final = _fuse(lists, weights, opts.fusion)
        ranks = {name: {cid: r for r, (cid, _) in enumerate(lst)} for name, lst in lists.items()}
        ordered = [cid for cid, _ in sorted(final.items(), key=lambda kv: -kv[1])]
        pool = ordered[: opts.top_k * 4 + 20] if allowed is None else ordered
        rows = col.get_chunks(pool)
        if allowed is not None:
            rows.update(col.get_chunks([c for c in confident_hop2 if c not in rows]))
            confident_hop2 = [c for c in confident_hop2 if c in rows and rows[c].doc_key in allowed]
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
        head = top_ids[: max(opts.top_k - 1, 0)]
        reserve = next((c for c in confident_hop2 if c not in head), None)
        if reserve is not None and reserve not in top_ids:
            # best confident multi-hop chunk the fusion did not surface: it takes the last slot
            rows.update(col.get_chunks([reserve]))
            if reserve in rows:
                top_ids = head + [reserve]
                final.setdefault(reserve, 0.0)
        ents_by_chunk = col.chunk_entities(top_ids)
        out_chunks, ctx_parts, used = [], [], 0
        for n, cid in enumerate(top_ids, 1):
            r = rows[cid]
            pages = _pages(r.page_start, r.page_end)
            out_chunks.append({
                "rank": n, "chunk_id": cid, "doc_key": r.doc_key, "doc_name": r.doc_name, "pages": pages,
                "section": r.context, "kind": r.kind, "text": r.text, "score": round(final[cid], 5),
                "signals": {k: (v[cid] + 1 if cid in v else None) for k, v in ranks.items()},
                "entities": [lab for lab, _ in ents_by_chunk.get(cid, [])[:12]],
            })
            head = f"[{n}] {r.doc_name}" + (f" — {pages}" if pages else "") + f" — {r.context}"
            block = f"{head}\n{r.text}"
            if used + len(block) > opts.max_context_chars and ctx_parts:
                break
            ctx_parts.append(block[: max(200, opts.max_context_chars - used)])
            used += len(block) + 2
        overview = None
        if opts.global_intent and _GLOBAL.search(query):
            overview = self.overview(tenant, collection)
            ctx_parts.insert(0, overview_context(overview))
        return {"query": query, "mode": opts.mode, "chunks": out_chunks,
                **({"overview": overview["topics"]} if overview else {}),
                "entities": [{k: v for k, v in m.items() if k != "id"} for m in matched_entities],
                # entities linked to the question by the best-matching lines: an LLM agent can
                # follow them with a second query when one retrieval round is not enough
                "bridges": bridge_info,
                "context": "\n\n".join(ctx_parts), "took_ms": round((time.time() - t0) * 1000, 1)}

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
                    cands.append((cov * cov / np.sqrt(max(df, 1)), eid, label, typ, df, key, cov))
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
        rows = col.get_chunks(confirm)
        seen_terms = set(" ".join(stem_text(r.context + "\n" + r.text) for r in rows.values()).split())
        forms = {t: query_forms(t) for t in words}
        df = col.term_doc_freq({f for fs in forms.values() for f in fs})
        for t, fs in forms.items():
            if any(df.get(f) for f in fs):
                continue
            found: dict[str, int] = {}
            surface = fold(t)
            for f in fs:
                if len(f) < 5:
                    continue
                limit = 2 if len(f) >= 8 else 1
                for term, n in col.vocab_near(f[:2], 5, len(f) + limit):
                    if term in found or term not in seen_terms:
                        continue
                    # whole stem within the limit, or the stem against the same-length start of
                    # the misspelt word ("execut" ~ "executoin": the typo kept Snowball from stemming)
                    if edit_distance(f, term, limit) <= limit or (
                            len(term) >= 5 and edit_distance(surface[:len(term)], term, 1) <= 1
                            and len(surface) - len(term) <= 4):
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
            mass += max((max(np.log((n - dfs[f] + 0.5) / (dfs[f] + 0.5)), 1e-6) for f in fs if dfs.get(f)),
                        default=0.0)
        if mass <= 0:
            return 1.0
        return float(min(1.0, top_score / (saturation * mass)))

    @staticmethod
    def _entity_list(col: Collection, matched: list[dict], n_chunks: int, opts: QueryOptions):
        """Chunks mentioning an entity the question names exactly, scored by the entities'
        idf. Frequent entities (above the bridge df cap) are not selective and are skipped."""
        max_df = max(opts.entity_min_df_cap, int(opts.entity_max_df * n_chunks))
        idf = {m["id"]: np.log(1 + n_chunks / max(m["df"], 1)) for m in matched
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
                alts: list[str] | None = None) -> tuple[list[tuple[int, float, bool]], list[dict]]:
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
        for vi, v in enumerate(variants):
            for k, (w, used) in find_bridges(v, q_keys, top_rows, idf, signature=signature).items():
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


def default_engine(data_dir: str | Path | None = None) -> RagEngine:
    from .embed import load_default_embedder

    from .paths import data_dir as _default_data_dir
    data_dir = data_dir or _default_data_dir()
    return RagEngine(data_dir, load_default_embedder(), EntityExtractor())
