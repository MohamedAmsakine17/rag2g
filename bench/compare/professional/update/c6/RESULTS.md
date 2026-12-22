| System | hit@5 | MRR | crosslang | lookup | multihop | noisy | semantic | table | q:ar | q:en | q:fr | peak RAM (working set) | peak commit | model+load | index | query p50 / p95 | avg passage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rag2g_graph | **0.77** | 0.60 | 4/10 | 11/12 | 6/10 | 7/8 | 10/12 | 8/8 | 13/20 | 18/20 | 15/20 | **315 MB** | 317 MB | 2.0 s | 0.3 s | 54 / 115 ms | 545 chars |
| rag2g_hybrid | **0.77** | 0.62 | 6/10 | 11/12 | 4/10 | 7/8 | 10/12 | 8/8 | 13/20 | 18/20 | 15/20 | **315 MB** | 317 MB | 2.0 s | 0.0 s | 43 / 71 ms | 533 chars |
| rag2g_lexical_graph | **0.72** | 0.52 | 4/10 | 10/12 | 5/10 | 7/8 | 10/12 | 7/8 | 14/20 | 17/20 | 12/20 | **67 MB** | 52 MB | 0.3 s | 0.3 s | 30 / 72 ms | 548 chars |

- **rag2g_graph**: RAG2G checkout, shared anchors, Granite 97m int8, cosine, max 3 per document
- **rag2g_hybrid**: RAG2G checkout, shared anchors, Granite 97m int8, cosine, max 3 per document
- **rag2g_lexical_graph**: RAG2G checkout, shared anchors, lexical only, max 3 per document
