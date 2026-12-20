| System | hit@5 | MRR | crosslang | lookup | multihop | noisy | semantic | table | q:ar | q:en | q:fr | peak RAM (working set) | peak commit | model+load | index | query p50 / p95 | avg passage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| langchain_minilm | **0.52** | 0.39 | 5/10 | 10/12 | 1/10 | 4/8 | 6/12 | 5/8 | 9/20 | 11/20 | 11/20 | **1581 MB** | 2011 MB | 17.6 s | 19.4 s | 30 / 43 ms | 811 chars |
| rag2g | **0.75** | 0.58 | 6/10 | 11/12 | 6/10 | 8/8 | 6/12 | 8/8 | 16/20 | 17/20 | 12/20 | **331 MB** | 329 MB | 3.2 s | 69.6 s | 49 / 116 ms | 492 chars |

- **langchain_minilm**: LangChain community loaders (.pptx via python-pptx: UnstructuredPowerPointLoader hung) + RecursiveCharacterTextSplitter 1000/200 + FAISS + sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 on CPU
- **rag2g**: rag2g default: graph mode, granite-embedding-97m-r2 int8 ONNX, SQLite FTS5 + sqlite-vec
