| System | hit@5 | MRR | budget | emissions | engineering | paired | procurement | tax | q:ar | q:en | q:fr | peak RAM (working set) | peak commit | model+load | index | query p50 / p95 | avg passage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chroma | **0.41** | 0.29 | 4/10 | 9/10 | 4/10 | 0/8 | 10/20 | 1/10 | 2/7 | 15/37 | 11/24 | **310 MB** | 313 MB | 1.9 s | 4.1 s | 24 / 34 ms | 794 chars |
| haystack_bm25 | **0.57** | 0.41 | 3/10 | 7/10 | 7/10 | 2/8 | 12/20 | 8/10 | 1/7 | 24/37 | 14/24 | **91 MB** | 83 MB | 0.3 s | 4.8 s | 17 / 22 ms | 953 chars |
| haystack_hybrid | **0.51** | 0.40 | 2/10 | 7/10 | 7/10 | 0/8 | 14/20 | 5/10 | 3/7 | 20/37 | 12/24 | **310 MB** | 312 MB | 2.0 s | 2.1 s | 122 / 147 ms | 884 chars |
| langchain_faiss | **0.41** | 0.29 | 4/10 | 9/10 | 4/10 | 0/8 | 10/20 | 1/10 | 2/7 | 15/37 | 11/24 | **310 MB** | 313 MB | 1.9 s | 4.1 s | 23 / 36 ms | 793 chars |
| langchain_hybrid | **0.47** | 0.35 | 3/10 | 5/10 | 7/10 | 0/8 | 13/20 | 4/10 | 3/7 | 18/37 | 11/24 | **310 MB** | 312 MB | 2.0 s | 2.9 s | 30 / 49 ms | 908 chars |
| llamaindex | **0.41** | 0.29 | 4/10 | 9/10 | 4/10 | 0/8 | 10/20 | 1/10 | 2/7 | 15/37 | 11/24 | **338 MB** | 318 MB | 3.3 s | 9.5 s | 78 / 91 ms | 793 chars |
| qdrant | **0.41** | 0.29 | 4/10 | 9/10 | 4/10 | 0/8 | 10/20 | 1/10 | 2/7 | 15/37 | 11/24 | **310 MB** | 313 MB | 2.0 s | 3.8 s | 27 / 38 ms | 793 chars |
| rag2g_bm25 | **0.59** | 0.50 | 3/10 | 7/10 | 9/10 | 0/8 | 13/20 | 8/10 | 2/7 | 24/37 | 14/24 | **42 MB** | 32 MB | 0.4 s | 0.0 s | 3 / 4 ms | 889 chars |
| rag2g_dense | **0.41** | 0.29 | 4/10 | 9/10 | 4/10 | 0/8 | 10/20 | 1/10 | 2/7 | 15/37 | 11/24 | **315 MB** | 317 MB | 2.5 s | 0.0 s | 25 / 40 ms | 793 chars |
| rag2g_graph | **0.71** | 0.51 | 7/10 | 9/10 | 7/10 | 1/8 | 16/20 | 8/10 | 4/7 | 26/37 | 18/24 | **315 MB** | 317 MB | 2.6 s | 0.4 s | 71 / 138 ms | 883 chars |
| rag2g_hybrid | **0.68** | 0.50 | 6/10 | 8/10 | 7/10 | 1/8 | 17/20 | 7/10 | 4/7 | 24/37 | 18/24 | **315 MB** | 317 MB | 2.2 s | 0.0 s | 43 / 88 ms | 882 chars |
| rag2g_lexical_graph | **0.71** | 0.54 | 4/10 | 8/10 | 8/10 | 2/8 | 16/20 | 10/10 | 3/7 | 28/37 | 17/24 | **77 MB** | 62 MB | 0.5 s | 0.3 s | 50 / 126 ms | 926 chars |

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
- **rag2g_lexical_graph**: RAG2G checkout, shared anchors, lexical only, max 3 per document
