| System | hit@5 | MRR | budget | emissions | engineering | paired | procurement | tax | q:ar | q:en | q:fr | peak RAM (working set) | peak commit | model+load | index | query p50 / p95 | avg passage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rag2g_graph | **0.90** | 0.66 | 9/10 | 9/10 | 9/10 | 7/8 | 18/20 | 9/10 | 6/7 | 33/37 | 22/24 | **315 MB** | 317 MB | 2.2 s | 0.3 s | 86 / 140 ms | 916 chars |
| rag2g_hybrid | **0.87** | 0.65 | 9/10 | 8/10 | 9/10 | 6/8 | 18/20 | 9/10 | 6/7 | 31/37 | 22/24 | **315 MB** | 317 MB | 2.1 s | 0.0 s | 48 / 100 ms | 920 chars |
| rag2g_lexical_graph | **0.87** | 0.69 | 9/10 | 8/10 | 9/10 | 6/8 | 17/20 | 10/10 | 5/7 | 31/37 | 23/24 | **78 MB** | 63 MB | 0.4 s | 0.3 s | 53 / 129 ms | 948 chars |

- **rag2g_graph**: RAG2G checkout, shared anchors, Granite 97m int8, cosine, max 3 per document
- **rag2g_hybrid**: RAG2G checkout, shared anchors, Granite 97m int8, cosine, max 3 per document
- **rag2g_lexical_graph**: RAG2G checkout, shared anchors, lexical only, max 3 per document
