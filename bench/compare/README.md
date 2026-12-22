# rag2g vs. typical local RAG stacks (retrieval only, CPU, 2 GB cap)

See the [shared-passage comparison](SHARED.md) for current measurements
of LangChain, LlamaIndex, Haystack, Qdrant, Chroma and RAG2G. It isolates
retrieval from file parsing. The historical end-to-end results below use
separate parsers, embedding models and chunking policies.

**Question:** on a modest machine, with no GPU and no LLM, which stack finds the right passage, and how much memory does it need?

## Results: sealed set c6 (scored once, 2026-12-20)

**The test set.** An independent agent wrote it, without seeing any rag2g code. Each system was scored exactly once on it.
- **Corpus:** 25 files describing a fictional aircraft maintenance company: 8 PDF, 5 DOCX, 3 XLSX (two price lists of about 540 rows each), 2 PPTX, 2 HTML, 2 MD, 2 TXT, 1 CSV. Languages: 8 French, 9 English, 6 Arabic and 2 bilingual files, about 95 printed pages.
- **Built-in traps:** near-duplicate contracts, an old and a new price list, and look-alike names in Latin and Arabic script.
- **Questions:** 60, with 20 each in French, English and Arabic.

| System | hit@5 | MRR | cross-lang | lookup | multi-hop | noisy | semantic | table | AR q | EN q | FR q | peak RAM (working set) | peak commit | under a 2 GB cap | index 25 files | query p50 / p95 | avg passage |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **rag2g 0.4.0** | **0.75** | **0.58** | 6/10 | 11/12 | **6/10** | **8/8** | 6/12 | **8/8** | **16/20** | **17/20** | 12/20 | **331 MB** | **329 MB** | ✅ | 69.6 s | 49 / 116 ms | 492 chars |
| LangChain + FAISS + multilingual MiniLM | 0.52 | 0.39 | 5/10 | 10/12 | 1/10 | 4/8 | 6/12 | 5/8 | 9/20 | 11/20 | 11/20 | 1581 MB | 2011 MB | ✅ (just) | 19.4 s | 30 / 43 ms | 811 chars |
| LlamaIndex + BGE-M3 | – | – | | | | | | | | | | – | 1031 MB when it crashed | ❌ crashed (0xC0000005) while encoding | – | – | – |

- On 25 questions, both systems found the answer.
- rag2g found 20 that LangChain missed. LangChain found 6 that rag2g missed. 9 were missed by both.
- rag2g's passages are *shorter*. Longer passages make "answer in the top 5" easier, so passage size doesn't explain rag2g's lead.

**Where rag2g loses**
- **Indexing time:** about 3.5× slower, because it extracts entities and builds the graph. Both used 4 threads.
- **Query latency:** a little higher.
- **French questions:** only 12/20 for rag2g on this set.

**Not measured:** LlamaIndex + BGE-M3 accuracy. BGE-M3 is the popular multilingual model; its fp32 weights alone are 2.2 GB. It loaded, then crashed on its first large allocation under the 2 GB cap. With more memory it would run. That run wasn't done here: the PC had about 4 GB free, and a 4 GB run would have made it swap.

## Setup, the same for every system
- Windows 10, i5-12600K, 16 GB.
- Every run uses: a hard 2 GB cap on committed memory (Windows job object, `bench/run_capped.py`); 4 CPU threads (`OMP_NUM_THREADS=4`; for rag2g, `RAG_THREADS=2 RAG_EMBED_PARALLEL=2`); below-normal priority; one fresh process per system; top 5; no translations and no LLM.
- **Each stack's own documented defaults.** The only exception: LangChain's `UnstructuredPowerPointLoader` hung for more than 1 h on one 6-slide deck (single core, pure Python), so slides were read with python-pptx for that stack.
  - LangChain: `langchain-community` loaders (PyPDF, Docx2txt, UnstructuredExcel, BSHTML, CSV, Text), `RecursiveCharacterTextSplitter(1000, 200)`, FAISS, `paraphrase-multilingual-MiniLM-L12-v2`.
  - LlamaIndex: `SimpleDirectoryReader`, the default `SentenceSplitter`, `VectorStoreIndex`, `BAAI/bge-m3`.
  - rag2g: defaults, graph mode.
- **Scoring (`score.py`), the same for all:** a question is a hit when an expected string appears in a top-5 passage that comes from a gold document. Accents, case, spaces, Arabic diacritics and presentation forms are ignored. About 7 expected strings are very short (1–4 characters), which is lenient for every system alike.

## Reproduce
```bash
# rag2g (its own venv)
python bench/run_capped.py 2048 -- python bench/compare/run_rag2g.py bench/corpus6 bench/questions_c6_test.json bench/compare/results_c6
# the other stacks: separate venv with torch (CPU), llama-index-core, llama-index-embeddings-huggingface,
# llama-index-readers-file, langchain-community, langchain-huggingface, langchain-text-splitters, faiss-cpu,
# "unstructured[xlsx,pptx]", sentence-transformers, docx2txt, pypdf, beautifulsoup4, psutil
python bench/run_capped.py 2048 -- <venv>/python bench/compare/run_langchain.py  bench/corpus6 bench/questions_c6_test.json bench/compare/results_c6
python bench/run_capped.py 2048 -- <venv>/python bench/compare/run_llamaindex.py bench/corpus6 bench/questions_c6_test.json bench/compare/results_c6
python bench/compare/score.py bench/questions_c6_test.json bench/compare/results_c6
```
The set is now spent: rag2g must not be tuned on it. Any number reported for it after this date is not blind.
