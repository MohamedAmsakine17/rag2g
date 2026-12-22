"""Entity <-> chunk graph and Personalized PageRank on scipy sparse matrices.

Design (LinearRAG / SPRIG style, re-implemented — no LLM, no relation extraction):
  * nodes  = entities and chunks; an edge links an entity to every chunk mentioning it
  * weight = (1 + log tf) * df^-0.5   -> hub entities ("ARIN" in every doc) are damped
  * chunks of the same document are also chained (prev/next) with a small weight
  * retrieval = PPR seeded by the hybrid (BM25 + dense) top-k chunks and by the
    entities found in the query; a few power iterations on the bipartite graph.

Memory: two CSR matrices of nnz float32 + int32 -> ~16 bytes per mention.
100k chunks x ~15 mentions = 1.5M nnz = ~24 MB.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp


HUB_MIN_DF = 50
GRAPH_FORMAT = "2"      # bump when the build rules change: cached graphs are then rebuilt


@dataclass
class Graph:
    ec: sp.csr_matrix          # entity x chunk, row-normalised   (entity -> chunk step)
    ce: sp.csr_matrix          # chunk x entity, row-normalised   (chunk -> entity step)
    seq: sp.csr_matrix         # chunk x chunk, neighbours in same document
    n_entities: int
    n_chunks: int

    # ------------------------------------------------------------ build
    @classmethod
    def build(cls, mentions: np.ndarray, n_entities: int, n_chunks: int,
              doc_of_chunk: np.ndarray, hub_prune_frac: float = 0.01) -> "Graph":
        """mentions: int64 array of shape (m, 3) = (entity_idx, chunk_idx, tf)."""
        if len(mentions) == 0:
            z = sp.csr_matrix((max(n_entities, 1), max(n_chunks, 1)), dtype=np.float32)
            return cls(z, z.T.tocsr(), sp.csr_matrix((max(n_chunks, 1),) * 2, dtype=np.float32),
                       n_entities, n_chunks)
        e, c, tf = mentions[:, 0], mentions[:, 1], mentions[:, 2].astype(np.float32)
        df = np.bincount(e, minlength=n_entities).astype(np.float32)

        # drop the top 1 % most frequent entities when they cover >5 % of chunks AND more than
        # HUB_MIN_DF chunks: pure hubs. (Without the floor, a small corpus loses the very tender
        # reference everyone asks about: 19 mentions in 341 chunks is not a hub.)
        keep = np.ones(n_entities, dtype=bool)
        if n_entities >= 100 and hub_prune_frac > 0:
            k = max(1, int(n_entities * hub_prune_frac))
            top = np.argpartition(-df, k)[:k]
            keep[top[df[top] > max(0.05 * n_chunks, HUB_MIN_DF)]] = False
        m = keep[e]
        e, c, tf = e[m], c[m], tf[m]

        w = ((1.0 + np.log(np.maximum(tf, 1.0))) / np.sqrt(np.maximum(df[e], 1.0))).astype(np.float32)
        raw = sp.csr_matrix((w, (e.astype(np.int32), c.astype(np.int32))), shape=(n_entities, n_chunks))
        del w, e, c, tf
        raw.sum_duplicates()
        ce = _row_normalise(raw.T.tocsr())       # transpose copy first, then normalise raw in place
        ec = _row_normalise(raw)

        # sequential edges between consecutive chunks of the same document
        idx = np.arange(n_chunks - 1)
        same = doc_of_chunk[:-1] == doc_of_chunk[1:]
        a, b = idx[same], idx[same] + 1
        ones = np.ones(len(a) * 2, dtype=np.float32)
        seq = sp.csr_matrix((ones, (np.r_[a, b], np.r_[b, a])), shape=(n_chunks, n_chunks))
        seq = _row_normalise(seq)
        return cls(ec, ce, seq, n_entities, n_chunks)

    # ------------------------------------------------------------ persistence
    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("ec", "ce", "seq"):
            sp.save_npz(folder / f"{name}.npz", getattr(self, name), compressed=False)
        np.save(folder / "shape.npy", np.array([self.n_entities, self.n_chunks]))

    @classmethod
    def load(cls, folder: Path) -> "Graph | None":
        if not (folder / "shape.npy").exists():
            return None
        n_e, n_c = (int(x) for x in np.load(folder / "shape.npy"))
        mats = [sp.load_npz(folder / f"{n}.npz").tocsr() for n in ("ec", "ce", "seq")]
        return cls(*mats, n_entities=n_e, n_chunks=n_c)

    # ------------------------------------------------------------ retrieval
    def ppr(self, chunk_seeds: dict[int, float], entity_seeds: dict[int, float],
            alpha: float = 0.15, iters: int = 8, seq_weight: float = 0.15) -> np.ndarray:
        """Personalised PageRank over the bipartite graph; returns a score per chunk.

        State is split in (x_e, x_c). One step: chunk mass flows to its entities and
        (a little) to neighbouring chunks, entity mass flows to its chunks.
        """
        n_e, n_c = self.n_entities, self.n_chunks
        s_c = np.zeros(n_c, dtype=np.float32)
        s_e = np.zeros(n_e, dtype=np.float32)
        for i, w in chunk_seeds.items():
            if 0 <= i < n_c:
                s_c[i] += w
        for i, w in entity_seeds.items():
            if 0 <= i < n_e:
                s_e[i] += w
        total = s_c.sum() + s_e.sum()
        if total <= 0:
            return np.zeros(n_c, dtype=np.float32)
        s_c /= total
        s_e /= total
        if n_e == 0:
            # The empty graph has no edges. Older cached CSR files use a
            # placeholder row, which cannot be multiplied by an empty vector.
            return s_c
        x_c, x_e = s_c.copy(), s_e.copy()
        ecT, ceT, seqT = self.ec.T, self.ce.T, self.seq.T
        no_entity = (np.diff(self.ce.indptr) == 0).astype(np.float32)   # dangling chunks
        for _ in range(iters):
            to_e = ceT @ x_c                      # chunks -> entities
            to_c = ecT @ x_e                      # entities -> chunks
            to_c_seq = seqT @ x_c                 # chunk -> neighbour chunk
            new_c = to_c + seq_weight * to_c_seq + x_c * no_entity   # dangling mass stays put
            new_e = (1.0 - seq_weight) * to_e
            x_c = alpha * s_c + (1 - alpha) * new_c
            x_e = alpha * s_e + (1 - alpha) * new_e
        return x_c.astype(np.float32)


def _row_normalise(m: sp.csr_matrix) -> sp.csr_matrix:
    """Row-stochastic in place (no diag @ m product, which would copy the whole matrix)."""
    m = m.tocsr()
    if m.dtype != np.float32:
        m = m.astype(np.float32)
    sums = np.asarray(m.sum(axis=1), dtype=np.float32).ravel()
    sums[sums == 0] = 1.0
    m.data /= np.repeat(sums, np.diff(m.indptr))
    return m


def idf_weight(df: int, n_chunks: int) -> float:
    return math.log(1 + n_chunks / max(df, 1))
