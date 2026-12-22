| System | hit@5 | MRR | crosslang | lookup | multihop | noisy | semantic | table | q:ar | q:en | q:fr | peak RAM (working set) | peak commit | model+load | index | query p50 / p95 | avg passage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chroma | **0.68** | 0.53 | 6/10 | 11/12 | 5/10 | 7/8 | 7/12 | 5/8 | 12/20 | 14/20 | 15/20 | **310 MB** | 313 MB | 2.1 s | 2.4 s | 20 / 31 ms | 512 chars |
| haystack_bm25 | **0.52** | 0.42 | 1/10 | 11/12 | 1/10 | 6/8 | 5/12 | 7/8 | 12/20 | 10/20 | 9/20 | **75 MB** | 67 MB | 0.2 s | 2.1 s | 4 / 8 ms | 473 chars |
| haystack_hybrid | **0.65** | 0.51 | 3/10 | 11/12 | 1/10 | 7/8 | 10/12 | 7/8 | 12/20 | 13/20 | 14/20 | **310 MB** | 313 MB | 1.8 s | 1.8 s | 74 / 90 ms | 516 chars |
| langchain_faiss | **0.68** | 0.53 | 6/10 | 11/12 | 5/10 | 7/8 | 7/12 | 5/8 | 12/20 | 14/20 | 15/20 | **310 MB** | 313 MB | 1.8 s | 2.8 s | 20 / 29 ms | 512 chars |
| langchain_hybrid | **0.62** | 0.49 | 1/10 | 11/12 | 1/10 | 7/8 | 10/12 | 7/8 | 12/20 | 12/20 | 13/20 | **310 MB** | 313 MB | 1.8 s | 2.3 s | 23 / 36 ms | 498 chars |
| llamaindex | **0.68** | 0.53 | 6/10 | 11/12 | 5/10 | 7/8 | 7/12 | 5/8 | 12/20 | 14/20 | 15/20 | **310 MB** | 313 MB | 2.1 s | 4.5 s | 33 / 59 ms | 512 chars |
| qdrant | **0.68** | 0.53 | 6/10 | 11/12 | 5/10 | 7/8 | 7/12 | 5/8 | 12/20 | 14/20 | 15/20 | **310 MB** | 313 MB | 2.7 s | 2.6 s | 21 / 33 ms | 512 chars |
| rag2g_bm25 | **0.62** | 0.47 | 3/10 | 10/12 | 2/10 | 6/8 | 9/12 | 7/8 | 13/20 | 13/20 | 11/20 | **38 MB** | 27 MB | 0.6 s | 0.0 s | 3 / 6 ms | 465 chars |
| rag2g_dense | **0.68** | 0.53 | 6/10 | 11/12 | 5/10 | 7/8 | 7/12 | 5/8 | 12/20 | 14/20 | 15/20 | **315 MB** | 317 MB | 2.7 s | 0.0 s | 24 / 33 ms | 512 chars |
| rag2g_graph | **0.75** | 0.61 | 5/10 | 11/12 | 6/10 | 7/8 | 9/12 | 7/8 | 13/20 | 17/20 | 15/20 | **315 MB** | 317 MB | 1.9 s | 0.4 s | 50 / 111 ms | 519 chars |
| rag2g_hybrid | **0.68** | 0.61 | 5/10 | 11/12 | 4/10 | 6/8 | 9/12 | 6/8 | 10/20 | 16/20 | 15/20 | **316 MB** | 317 MB | 1.9 s | 0.0 s | 40 / 66 ms | 518 chars |

- **chroma**: chromadb 1.5.9, shared anchors, Granite 97m int8, cosine
- **haystack_bm25**: haystack-ai 3.3.0, shared anchors, lexical only
- **haystack_hybrid**: haystack-ai 3.3.0, shared anchors, Granite 97m int8, cosine, BM25 + dense RRF (50 per channel)
- **langchain_faiss**: langchain-community 0.4.2, shared anchors, Granite 97m int8, cosine
- **langchain_hybrid**: langchain-community 0.4.2, shared anchors, Granite 97m int8, cosine, BM25 + dense RRF (50 per channel)
- **llamaindex**: llama-index-core 0.14.25, shared anchors, Granite 97m int8, cosine
- **qdrant**: qdrant-client 1.20.1, shared anchors, Granite 97m int8, cosine
- **rag2g_bm25**: RAG2G checkout, shared anchors, lexical only, max 3 per document
- **rag2g_dense**: RAG2G checkout, shared anchors, Granite 97m int8, cosine, no document cap
- **rag2g_graph**: RAG2G checkout, shared anchors, Granite 97m int8, cosine, max 3 per document
- **rag2g_hybrid**: RAG2G checkout, shared anchors, Granite 97m int8, cosine, max 3 per document
