"""Global questions without an LLM: "what are the main topics of these documents?"

Chunk vectors are clustered (spherical k-means, k-means++ start, on a sample of at most
20,000 chunks; every chunk is then assigned in slices, so memory stays bounded at any scale).
Each topic is described by what makes it different from the rest of the collection:
  * distinctive words: share of the topic's chunks containing the word x idf in the collection
  * entities mentioned in many of its chunks but rare elsewhere
  * its main documents, and the two chunks closest to its centre.
The result is cached per collection data version.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from .text import fold, is_stop, stem, tokens

SAMPLE = 20_000
SLICE = 10_000
_WORDISH = re.compile(r"^[^\W\d_]{3,}$")


def _unit(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def _kmeans(x: np.ndarray, k: int, iters: int = 25, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cent = [x[rng.integers(len(x))]]
    d = 1.0 - x @ cent[0]
    for _ in range(1, k):                                   # k-means++ (cosine distance)
        p = np.maximum(d, 0) ** 2
        cent.append(x[rng.choice(len(x), p=p / p.sum())] if p.sum() > 0 else x[rng.integers(len(x))])
        d = np.minimum(d, 1.0 - x @ cent[-1])
    c = np.stack(cent)
    for _ in range(iters):
        lab = np.argmax(x @ c.T, axis=1)
        new = np.stack([x[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        new = _unit(new)
        if np.allclose(new, c, atol=1e-5):
            break
        c = new
    return c


def build_overview(col, topics: int | None = None) -> dict:
    with col._db_lock:
        ids = [r[0] for r in col.db.execute("SELECT id FROM chunks ORDER BY id")]
    n = len(ids)
    if n == 0:
        return {"topics": [], "chunks": 0}
    k = topics or int(min(12, max(2, round(math.sqrt(n / 6)))))
    k = max(1, min(k, n))
    rng = np.random.default_rng(0)
    sample_ids = ids if n <= SAMPLE else [ids[i] for i in sorted(rng.choice(n, SAMPLE, replace=False))]
    vecs = col.vectors(sample_ids)
    xs = _unit(np.stack([vecs[i] for i in sample_ids if i in vecs]))
    cent = _kmeans(xs, k)
    del xs, vecs

    label = np.empty(n, dtype=np.int32)
    sim = np.empty(n, dtype=np.float32)
    for i in range(0, n, SLICE):                            # assign every chunk, slice by slice
        part = ids[i:i + SLICE]
        v = col.vectors(part)
        x = _unit(np.stack([v.get(c, np.zeros(cent.shape[1], np.int8)) for c in part]))
        s = x @ cent.T
        label[i:i + len(part)] = s.argmax(1)
        sim[i:i + len(part)] = s.max(1)

    idx = np.asarray(ids)
    out = []
    for j in range(k):
        members = idx[label == j]
        if len(members) == 0:
            continue
        msim = sim[label == j]
        central = members[np.argsort(-msim)[:2]].tolist()
        pick = members if len(members) <= 400 else members[rng.choice(len(members), 400, replace=False)]
        rows = col.get_chunks(pick.tolist())
        stem_df: Counter = Counter()
        surface: dict[str, Counter] = {}
        docs: Counter = Counter()
        for r in rows.values():
            docs[r.doc_name] += 1
            seen = set()
            for t in tokens(r.context.split(" > ")[-1] + " " + r.text):
                if not _WORDISH.match(t) or is_stop(t):
                    continue
                st = stem(t)
                surface.setdefault(st, Counter())[t.lower()] += 1
                if st not in seen:
                    seen.add(st)
                    stem_df[st] += 1
        gdf = col.term_doc_freq(list(stem_df))
        m = max(len(rows), 1)
        scored = sorted(((c / m) * math.log((n + 1) / (gdf.get(st, c) + 1)), st)
                        for st, c in stem_df.items() if c >= 2 or m < 4)
        words = [surface[st].most_common(1)[0][0] for _, st in reversed(scored[-10:])]
        ents = _topic_entities(col, pick.tolist(), n)
        central_rows = col.get_chunks(central)
        out.append({
            "topic": len(out) + 1,
            "chunks": int(len(members)),
            "share": round(len(members) / n, 3),
            "keywords": words,
            "entities": ents,
            "documents": [d for d, _ in docs.most_common(5)],
            "examples": [{"doc_name": central_rows[c].doc_name, "section": central_rows[c].context,
                          "text": central_rows[c].text[:300]} for c in central if c in central_rows],
        })
    out.sort(key=lambda t: -t["chunks"])
    for i, t in enumerate(out, 1):
        t["topic"] = i
    return {"chunks": n, "topics": out}


def _topic_entities(col, chunk_ids: list[int], n_total: int, limit: int = 8) -> list[str]:
    per = col.chunk_entities(chunk_ids)
    cnt: Counter = Counter()
    for ents in per.values():
        for lab, typ in set(ents):
            if typ in ("nom", "per", "org", "sigle", "loc", "misc", "reference"):
                cnt[(lab, typ)] += 1
    if not cnt:
        return []
    labels = [lab for lab, _ in cnt]
    with col._db_lock:
        dfs: dict[str, int] = {}
        for i in range(0, len(labels), 900):
            part = labels[i:i + 900]
            q = ",".join("?" * len(part))
            for lab, df in col.db.execute(f"SELECT label, MAX(df) FROM entities WHERE label IN ({q}) GROUP BY label", part):
                dfs[lab] = df
    m = max(len(chunk_ids), 1)
    scored = sorted(cnt.items(), key=lambda kv: -(kv[1] / m) * math.log((n_total + 1) / (dfs.get(kv[0][0], 1) + 1)))
    out, seen = [], set()
    for (lab, _), c in scored:
        f = fold(lab)
        if c >= 2 and f not in seen:
            seen.add(f)
            out.append(lab)
        if len(out) >= limit:
            break
    return out


def overview_context(ov: dict) -> str:
    """The overview as a prompt block an LLM can summarise from."""
    lines = [f"Collection overview: {ov['chunks']} passages in {len(ov['topics'])} topics."]
    for t in ov["topics"]:
        lines.append(f"Topic {t['topic']} ({round(100 * t['share'])}% of passages): "
                     f"{', '.join(t['keywords'][:8])}"
                     + (f" | entities: {', '.join(t['entities'][:6])}" if t["entities"] else "")
                     + f" | documents: {', '.join(t['documents'][:4])}")
        for ex in t["examples"][:1]:
            lines.append(f"  e.g. {ex['doc_name']} — {ex['text'][:200].strip()}")
    return "\n".join(lines)
