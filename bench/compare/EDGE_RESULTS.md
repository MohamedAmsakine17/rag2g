# RAG2G resource and retrieval measurements

## C6 comparison

Windows CPU runs used the 25-file C6 fixture, 60 questions and a 2,048 MiB process commit limit. RAG2G used Granite int8 with adaptive ranking and no query cache. The LangChain results come from the [archived MiniLM and FAISS run](results_c6/langchain_minilm.json) scored again with the same script. C6 has informed development since the original evaluation. This comparison covers these configurations and is unsuitable for claims about the market as a whole.

| Configuration | Top five | First 800 characters of each hit | Peak working set | Median / p95 | Index time |
|---|---:|---:|---:|---:|---:|
| RAG2G graph | 53/60 | 37/60 | 313 MiB | 50 / 106 ms | 68.5 s |
| RAG2G hybrid | 49/60 | 35/60 | 317 MiB | 36 / 57 ms | 67.4 s |
| LangChain, FAISS, MiniLM | 31/60 | 30/60 | 1,581 MiB | 30 / 43 ms | 19.4 s |

The score requires an expected string in a passage from an expected document. It can reward longer passages. Mean passage lengths were 932, 925 and 811 characters respectively. The 800-character column applies an identical prefix limit after ranking. Indexing, chunking and models differ. Other local checks ran during parts of the capped runs. Time measurements can vary with load.

Reproduce with [the benchmark instructions](README.md). Append `--adaptive` to the RAG2G command for graph mode and `--adaptive --hybrid` for hybrid. Write to a new output directory to keep the archived run intact.

## Resource changes on 303 local queries

These separate warm-index measurements use the combined C3 through C6 and multilingual question sets. They use two inference threads and measure the query call from the caller. The optimization comparison uses the working tree immediately before changing text normalization and field extraction. All 303 graph queries returned identical ranked IDs and context text in default prompt mode.

| Adaptive graph | Mean wall time | Mean process CPU | Mean Granite tokens | Matching prompt |
|---|---:|---:|---:|---:|
| Before | 36.47 ms | 67.04 ms | 1,598 | 256/303 |
| After | 28.58 ms | 55.85 ms | 1,598 | 256/303 |
| Regular packing capped at 2,800 characters | 27.16 ms | 53.27 ms | 783 | 219/303 |
| Compact packing capped at 2,800 characters | 29.54 ms | 57.14 ms | 863 | 235/303 |

Tokens were counted without truncation or special tokens. A downstream generator can have a different tokenizer. Prompt hits are scored on the rendered citation text. Compact mode keeps the ranked passages available in the Python and HTTP response but can omit important details from the prompt. The compact selection rule was tuned on these fixtures. [RECOMP](https://arxiv.org/abs/2310.04408) describes extractive context compression. This implementation uses a deterministic scoring rule without a learned compressor.

In a separate 256 KiB per-collection cache run, 303 immediate repeats had median latency 0.33 ms versus 25.09 ms for first calls. No output differences remained after excluding timing and cache metadata. This measures exact repeats. Real savings depend on the repeat rate and document changes. CPU time and prompt length are proxies for resource use. Power consumption on a physical robot remains unmeasured.
