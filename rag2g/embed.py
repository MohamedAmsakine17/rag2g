"""Torch-free embeddings on ONNX Runtime.

Memory rules taken from the research (onnxruntime#11627, fastembed 0.10 notes):
  * enable_cpu_mem_arena=False and enable_mem_pattern=False: the default arena grows
    to the largest batch ever seen and never shrinks with variable-length text;
  * texts are truncated to `max_tokens` (chunks are ~300 tokens anyway).

One text per run, several runs in flight (`parallel` threads sharing one session):
  * the quantized models use DYNAMIC int8 quantization, whose activation scales are
    computed over the whole input tensor: a text embedded inside a batch gets a vector
    that depends on its batch neighbours (measured: cosine 0.96 between the same chunk
    alone and in a batch of 41). Queries are always embedded alone, so documents are too;
  * no padding, and ORT releases the GIL: 16.5 chunks/s with 8 in flight vs 7.0 chunks/s
    with length-sorted batches (97m quint8, 16-thread CPU), weights shared (+45 MB peak).

Vectors are L2-normalised float32; `to_int8` gives the per-vector max-abs scaled
int8 form stored in sqlite-vec (cosine is scale invariant, so no scale is stored).
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


class OnnxEmbedder:
    def __init__(self, model_dir: str | Path, onnx_file: str | None = None,
                 max_tokens: int = 512, threads: int | None = None, parallel: int | None = None,
                 query_prefix: str = "", doc_prefix: str = ""):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        if onnx_file is None:
            cands = sorted(model_dir.glob("*.onnx")) + sorted((model_dir / "onnx").glob("*.onnx"))
            quant = [c for c in cands if "int8" in c.name or "quint8" in c.name or "qint8" in c.name]
            onnx_path = (quant or cands)[0]
        else:
            onnx_path = model_dir / onnx_file
        self.name = f"{model_dir.name}/{onnx_path.name}"

        pooling = "cls"
        pcfg = model_dir / "1_Pooling" / "config.json"
        if pcfg.exists():
            cfg = json.loads(pcfg.read_text())
            pooling = "mean" if cfg.get("pooling_mode_mean_tokens") else "cls"
        self.pooling = pooling
        # A filename is not a model revision. Hash once, without loading weights into RAM.
        digest = hashlib.sha256(json.dumps(
            ["int8-v1", pooling, max_tokens, query_prefix, doc_prefix]
        ).encode())
        for path in (onnx_path, model_dir / "tokenizer.json"):
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
        self.fingerprint = digest.hexdigest()

        # tokenizer first: parsing tokenizer.json spikes ~250 MB then settles at ~50 MB;
        # loading it before the ONNX session keeps the two load spikes from stacking.
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(max_length=max_tokens)
        self.tok.no_padding()

        so = ort.SessionOptions()
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        cpus = os.cpu_count() or 2
        so.intra_op_num_threads = threads or min(2, cpus)
        so.inter_op_num_threads = 1
        # Leave the CPU available for graph traversal and the robot controller
        # once a short inference finishes.
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=so,
                                            providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.parallel = max(1, parallel or min(8, cpus // so.intra_op_num_threads))
        self._pool: ThreadPoolExecutor | None = None
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix
        self.dim = int(self._run([self.tok.encode("dimension probe")])[0].shape[0])

    # -------------------------------------------------------------- public
    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self.query_prefix + text])[0]

    # -------------------------------------------------------------- internals
    def _embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        encs = self.tok.encode_batch(texts)
        out = np.zeros((len(encs), self.dim), dtype=np.float32)
        if self.parallel > 1 and len(encs) > 1:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(self.parallel, thread_name_prefix="embed")
            for i, v in enumerate(self._pool.map(lambda e: self._run([e])[0], encs)):
                out[i] = v
        else:
            for i, e in enumerate(encs):
                out[i] = self._run([e])[0]
        return out

    def _run(self, encs) -> np.ndarray:
        L = max(len(e.ids) for e in encs)
        ids = np.zeros((len(encs), L), dtype=np.int64)
        mask = np.zeros((len(encs), L), dtype=np.int64)
        for r, e in enumerate(encs):
            ids[r, :len(e.ids)] = e.ids
            mask[r, :len(e.ids)] = 1
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(ids)
        feeds = {k: v for k, v in feeds.items() if k in self.input_names}
        hidden = self.session.run(None, feeds)[0]            # (B, L, H)
        if self.pooling == "mean":
            m = mask[..., None].astype(np.float32)
            vec = (hidden * m).sum(1) / np.maximum(m.sum(1), 1e-9)
        else:
            vec = hidden[:, 0]
        vec = vec.astype(np.float32)
        vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
        return vec


def to_int8(vecs: np.ndarray) -> np.ndarray:
    """Per-vector max-abs scaling to int8 (cosine-preserving up to rounding)."""
    v = np.atleast_2d(vecs).astype(np.float32)
    scale = 127.0 / np.maximum(np.abs(v).max(axis=1, keepdims=True), 1e-12)
    return np.clip(np.rint(v * scale), -127, 127).astype(np.int8)


def load_default_embedder(models_root: str | Path | None = None) -> OnnxEmbedder:
    from .paths import ensure_model, models_dir
    root = Path(models_root or models_dir())
    name = os.environ.get("RAG_EMBED_MODEL", "granite-97m-r2")
    ensure_model(root, name)
    return OnnxEmbedder(root / name,
                        max_tokens=int(os.environ.get("RAG_EMBED_MAX_TOKENS", "512")),
                        threads=int(os.environ["RAG_THREADS"]) if os.environ.get("RAG_THREADS") else None,
                        parallel=int(os.environ["RAG_EMBED_PARALLEL"]) if os.environ.get("RAG_EMBED_PARALLEL") else None)
