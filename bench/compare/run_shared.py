"""Retrieval only. Run each backend in a fresh process after prepare_shared.py."""
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

START = time.time()
os.environ.update(ANONYMIZED_TELEMETRY="False", HAYSTACK_TELEMETRY_ENABLED="False",
                  LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false",
                  OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4", RAG_THREADS="2",
                  RAG_EMBED_PARALLEL="2", RAG_QUERY_CACHE_KB="0", RAYON_NUM_THREADS="4")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from common import run
from rag2g.embed import load_default_embedder, to_int8

PACKAGES = {"qdrant": "qdrant-client", "chroma": "chromadb", "llamaindex": "llama-index-core",
            "langchain_hybrid": "langchain-community", "langchain_faiss": "langchain-community",
            "haystack_hybrid": "haystack-ai", "haystack_bm25": "haystack-ai"}


def unit(vector):
    v = np.asarray(vector, dtype=np.float32)
    return (v / max(float(np.linalg.norm(v)), 1e-12)).tolist()


def build(name, rows):
    if name in ("langchain_faiss", "langchain_hybrid"):
        from langchain_core.embeddings import Embeddings
        from langchain_community.vectorstores import FAISS

        class LiveQuery(Embeddings):
            def embed_documents(self, texts):
                raise RuntimeError("Expected precomputed vectors")

            def embed_query(self, text):
                return self.vector

        live = LiveQuery()
        metadata = [{"chunk": r["id"]} for r in rows]
        db = FAISS.from_embeddings([(r["text"], r["vector"]) for r in rows], live,
                                   metadatas=metadata)
        retriever = db.as_retriever(search_kwargs={"k": 50 if name == "langchain_hybrid" else 5})
        if name == "langchain_hybrid":
            from langchain_classic.retrievers import EnsembleRetriever
            from langchain_community.retrievers import BM25Retriever
            lexical = BM25Retriever.from_texts([r["text"] for r in rows], metadatas=metadata, k=50)
            retriever = EnsembleRetriever(retrievers=[lexical, retriever], weights=[0.5, 0.5],
                                          id_key="chunk")

        def retrieve(q, v):
            live.vector = v
            return [doc.metadata["chunk"] for doc in retriever.invoke(q)[:5]]
        return retrieve

    if name == "qdrant":
        from qdrant_client import QdrantClient, models
        db = QdrantClient(":memory:")
        db.create_collection("shared", vectors_config=models.VectorParams(
            size=len(rows[0]["vector"]), distance=models.Distance.COSINE))
        db.upsert("shared", points=[models.PointStruct(id=r["id"], vector=r["vector"]) for r in rows])
        return lambda q, v: [p.id for p in db.query_points("shared", query=v, limit=5).points]

    if name == "chroma":
        import chromadb
        client = chromadb.EphemeralClient()
        coll = client.create_collection("shared", embedding_function=None,
                                        metadata={"hnsw:space": "cosine"})
        coll.add(ids=[str(r["id"]) for r in rows], embeddings=[r["vector"] for r in rows])
        return lambda q, v: [int(i) for i in coll.query(query_embeddings=[v], n_results=5,
                                                       include=[])["ids"][0]]

    if name == "llamaindex":
        from llama_index.core import VectorStoreIndex
        from llama_index.core.embeddings import BaseEmbedding
        from llama_index.core.schema import QueryBundle, TextNode

        class SuppliedOnly(BaseEmbedding):
            def _get_query_embedding(self, query):
                raise RuntimeError("Expected precomputed vectors")

            async def _aget_query_embedding(self, query):
                raise RuntimeError("Expected precomputed vectors")

            def _get_text_embedding(self, text):
                raise RuntimeError("Expected precomputed vectors")

        index = VectorStoreIndex(
            nodes=[TextNode(id_=str(r["id"]), text=r["text"], embedding=r["vector"]) for r in rows],
            embed_model=SuppliedOnly())
        retriever = index.as_retriever(similarity_top_k=5)
        return lambda q, v: [int(n.node.node_id) for n in retriever.retrieve(
            QueryBundle(query_str=q, embedding=v))]

    if name in ("haystack_bm25", "haystack_hybrid"):
        from haystack import Document
        from haystack.document_stores.in_memory import InMemoryDocumentStore
        from haystack.components.retrievers.in_memory import InMemoryBM25Retriever, InMemoryEmbeddingRetriever
        from haystack.components.joiners import DocumentJoiner
        store = InMemoryDocumentStore(embedding_similarity_function="cosine")
        store.write_documents([Document(id=str(r["id"]), content=r["text"],
                                        embedding=r["vector"] if name == "haystack_hybrid" else None)
                               for r in rows])
        bm25 = InMemoryBM25Retriever(document_store=store, top_k=50)
        dense = InMemoryEmbeddingRetriever(document_store=store, top_k=50)
        fusion = DocumentJoiner(join_mode="reciprocal_rank_fusion", top_k=5)

        def retrieve(q, v):
            docs = bm25.run(query=q)["documents"]
            if name == "haystack_hybrid":
                semantic = dense.run(query_embedding=v)["documents"]
                docs = fusion.run(documents=[docs, semantic])["documents"]
            return [int(d.id) for d in docs[:5]]
        return retrieve
    raise ValueError(name)


def main(system, folder, questions, out):
    ours = system in ("rag2g_graph", "rag2g_lexical_graph", "rag2g_hybrid", "rag2g_dense", "rag2g_bm25")
    lexical = system.endswith("_bm25") or system == "rag2g_lexical_graph"
    if not ours and system not in PACKAGES:
        raise ValueError(system)
    engine = None
    if ours:
        from rag2g.engine import QueryOptions, default_engine
        engine = default_engine(folder, lexical_only=lexical)
        model = engine.embedder
    else:
        model = None if lexical else load_default_embedder()
    if model and model.fingerprint != (folder / "fingerprint").read_text():
        raise ValueError("Query and document encoders differ")
    source = {}
    with (folder / "shared.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            source[row["id"]] = (row["file"], row["text"])
    files = {f for f, _ in source.values()}
    state = {}

    def index(_files):
        if ours:
            col = engine.collection("bench", "shared", create=False)
            if col.chunk_count() != len(source):
                raise ValueError("Index and exported passage counts differ")
            if system in ("rag2g_graph", "rag2g_lexical_graph"):
                col.graph()
            return
        with (folder / "shared.jsonl").open(encoding="utf8") as stream:
            rows = [json.loads(line) for line in stream]
        for row in rows:
            row["vector"] = unit(row["vector"]) if model else None
        state["search"] = build(system, rows)

    def search(q):
        if ours:
            mode = system.split("_", 1)[1]
            result = engine.query("bench", "shared", q, QueryOptions(
                top_k=5, mode=mode, adaptive=mode in ("graph", "hybrid", "lexical_graph"),
                max_per_doc=0 if mode == "dense" else 3))
            ids = [c["chunk_id"] for c in result["chunks"]]
        else:
            vector = unit(to_int8(model.embed_query(q))[0]) if model else None
            ids = state["search"](q, vector)
        if len(ids) != len(set(ids)) or len(ids) > 5:
            raise ValueError("Invalid retrieval IDs")
        # Never credit neighboring passages, even for adaptive RAG2G.
        return [source[i] for i in ids]

    package = "RAG2G checkout" if ours else PACKAGES[system] + " " + version(PACKAGES[system])
    setup = package + ", shared anchors, " + ("lexical only" if lexical else "Granite 97m int8, cosine")
    if system in ("haystack_hybrid", "langchain_hybrid"):
        setup += ", BM25 + dense RRF (50 per channel)"
    if ours:
        setup += ", no document cap" if system == "rag2g_dense" else ", max 3 per document"
    try:
        run(system, setup, folder, questions, out, index, search, START, file_names=sorted(files))
    finally:
        if engine:
            engine.close()


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
