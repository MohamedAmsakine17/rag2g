# Shared-passage retrieval benchmark

All systems search the same 385 passages from 25 C6 files. Each gets
60 questions in English, French and Arabic. [Results](results_shared_c6/RESULTS.md)
and [per-question ranks](results_shared_c6/ranks.csv) use the same expected
document and normalized substring rules as the historical C6 comparison.
Zero in the CSV means the top five missed. C6 has already informed development.
This is a regression benchmark, not a blind evaluation.

## Results on 22 December 2026

| Configuration | First | Top five | Median / p95 | Peak working set |
|---|---:|---:|---:|---:|
| RAG2G adaptive graph | 31 | 45 | 50 / 111 ms | 315 MiB |
| RAG2G adaptive hybrid | 33 | 41 | 40 / 66 ms | 316 MiB |
| Chroma | 27 | 41 | 20 / 31 ms | 310 MiB |
| LangChain FAISS | 27 | 41 | 20 / 29 ms | 310 MiB |
| Qdrant local | 27 | 41 | 21 / 33 ms | 310 MiB |
| RAG2G dense | 27 | 41 | 24 / 33 ms | 315 MiB |
| LlamaIndex | 27 | 41 | 33 / 59 ms | 310 MiB |
| Haystack hybrid | 25 | 39 | 74 / 90 ms | 310 MiB |
| LangChain hybrid | 24 | 37 | 23 / 36 ms | 310 MiB |
| RAG2G BM25 | 23 | 37 | 3 / 6 ms | 38 MiB |
| Haystack BM25 | 22 | 31 | 4 / 8 ms | 75 MiB |

All five dense configurations returned identical ordered passage texts and
document keys for all 60 queries. Graph retrieved 12 matches that dense
missed and lost eight that dense found. The margin of four questions is
small. RAG2G hybrid had the most first hits. RAG2G BM25 used the least
memory. LangChain's community adapter emitted a deprecation warning during
the run. Reproduce with the pinned versions.

## Systems selected

Approximate GitHub stars from the repository API on 2026-12-22 indicate
community visibility. They do not contribute to ranking.

| Repository | Stars | Local configuration |
|---|---:|---|
| [LangChain](https://github.com/langchain-ai/langchain) | 151k | FAISS alone, then FAISS and BM25 with equal-weight reciprocal rank fusion |
| [LlamaIndex](https://github.com/run-llama/llama_index) | 53k | In-memory VectorStoreIndex with a supplied embedding per node and query |
| [Qdrant](https://github.com/qdrant/qdrant) | 36k | Python client in local memory mode, cosine similarity |
| [Chroma](https://github.com/chroma-core/chroma) | 30k | Ephemeral client, cosine similarity |
| [Haystack](https://github.com/deepset-ai/haystack) | 27k | In-memory BM25 alone, then BM25 and dense retrieval with reciprocal rank fusion |

Chroma and Qdrant are vector-store controls. These measurements describe
the local clients only. The [RAGFlow](https://github.com/infiniflow/ragflow)
deployment recommends a larger host. [LightRAG](https://github.com/HKUDS/LightRAG)
and [Microsoft GraphRAG](https://github.com/microsoft/graphrag) merit a
separate graph-building evaluation with a declared LLM and indexing budget.
None of these three has a score in this suite.

## Interpretation

- The shared preparation step uses RAG2G's parser, headings, chunker and
  stored int8 Granite 97m vectors. This can favor its document representation.
  All vector runs encode each query live with the same fingerprint. External
  libraries receive unit-length floats converted from those int8 vectors.
  BM25 runs skip the encoder.
- Only the original passage and heading at each returned ID can earn credit.
  RAG2G adaptive ranking can inspect neighboring paragraphs, but adding them
  to the result cannot improve the score. Its keyword, hybrid and graph modes
  retain their three-per-document diversity cap. The dense control has no cap.
  Both external hybrid configurations fuse up to 50 results per channel.
- Each Windows worker runs serially with a 2,048 MiB committed-memory limit.
  Peak working set includes model loading. The index column measures backend
  setup from prepared data. RAG2G reopens SQLite while other systems populate
  in-memory indexes. Do not compare those times as ingestion throughput.
  The generated table's MB units use 1,048,576 bytes. Timings are single runs.
- Hits are retrieval matches. The suite does not test generation, answer
  correctness, power draw, full server deployments or large-index scaling.

## Reproduce

Run from the checkout in PowerShell using the project environment with
Granite installed and Python 3.10 for the comparison environment.

```powershell
python -m venv audit/compare-env
audit/compare-env/Scripts/python.exe -m pip install --upgrade pip
audit/compare-env/Scripts/python.exe -m pip install -r bench/compare/requirements-shared.txt
.venv/Scripts/python.exe bench/compare/shared_suite.py audit/compare-env/Scripts/python.exe audit/shared-run
```

Use a fresh work directory for a new corpus. To repeat the same run, append
`--reuse-index`. On non-Windows systems the runner uses separate processes
without applying a memory limit. Keep results from different trials in
separate directories.
