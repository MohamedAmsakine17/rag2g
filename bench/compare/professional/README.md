# Professional document retrieval • 22 December 2026

See the [adaptive retrieval follow-up](update/README.md) for the updated RAG2G modes. The original comparison is preserved below.

RAG2G graph and lexical graph tied on the frozen key. Lexical graph used 77 MiB peak working set and full graph used 315 MiB. Full graph retained two more hits in a supplemental context check. That difference is small on this sample. For an edge prototype, start with lexical graph and measure the whole application on the robot.

## Frozen question set

| Retriever | First / 60 | Top five / 68 | Both sources / 8 | Median / p95 ms | Peak working set MiB |
|---|---:|---:|---:|---:|---:|
| RAG2G lexical graph | 30 | 48 | 2 | 50 / 126 | 77 |
| RAG2G graph | 26 | 48 | 1 | 71 / 138 | 315 |
| RAG2G hybrid | 26 | 46 | 1 | 43 / 88 | 315 |
| RAG2G BM25 | 30 | 40 | 0 | 3 / 4 | 42 |
| Haystack BM25 | 21 | 39 | 2 | 17 / 22 | 91 |
| Haystack hybrid | 21 | 35 | 0 | 122 / 147 | 310 |
| LangChain hybrid | 19 | 32 | 0 | 30 / 49 | 310 |
| LangChain FAISS | 16 | 28 | 0 | 23 / 36 | 310 |
| Chroma | 16 | 28 | 0 | 24 / 34 | 310 |
| Qdrant local | 16 | 28 | 0 | 27 / 38 | 310 |
| LlamaIndex | 16 | 28 | 0 | 78 / 91 | 338 |
| RAG2G dense | 16 | 28 | 0 | 25 / 40 | 315 |

[Breakdown by domain, language, memory and package](RESULTS.md) · [Ranks, with 0 for misses](ranks.csv) · [Questions and source keys](questions.json) · [File hashes and publisher links](manifest.json)

The 25 files contain 1,762 passages. Twenty PDFs total 312 pages. The other files are two DOCX forms, two HTML annexes and one XLSX workbook. The 60 single-source questions include the following cases.

- 20 Moroccan procurement questions cover four tender packages already staged in this workspace. Some documents were previously converted or OCR processed. The Arabic and French notices compete with tender specifications and consultation rules.
- 10 engineering questions use the [LM2596](https://www.ti.com/lit/ds/symlink/lm2596.pdf) and [LM2576](https://www.ti.com/lit/ds/symlink/lm2576.pdf) datasheets, including circuit figures and electrical tables.
- 10 tax questions use near-identical [2023](https://www.irs.gov/pub/irs-prior/i8995--2023.pdf) and [2024](https://www.irs.gov/pub/irs-prior/i8995--2024.pdf) Form 8995 instructions.
- 10 French questions target the same fiscal year across Canada's [spring budget](https://www.budget.canada.ca/2024/report-rapport/anx1-fr.html) and [fall statement](https://www.budget.canada.ca/update-miseajour/2024/report-rapport/anx1-fr.html).
- 10 questions use the [UK 2024 reporting workbook](https://www.gov.uk/government/publications/greenhouse-gas-reporting-conversion-factors-2024), including units, fuel blends and parallel emissions columns.

Eight additional comparisons reuse facts from the single questions. All 68 were authored for this run and frozen before retrieval. The questions are correlated and the Moroccan corpus was previously used in development. This is a local diagnostic with 37 English, 24 French and 7 Arabic queries. It cannot establish a market ranking.

A single hit requires the specified source and a normalized answer string plus any required terms in the same anchor. A comparison counts once both targets appear within the first five. Its rank is the later of the two first matches. Only single-source questions can score first place. All targets had matches in the index. A matching number alone can still be misleading.

## Supplemental context check

After inspecting repeated answers across the indexed passages, [check.py](check.py) adds source cues to 12 single keys and their paired uses. For instance, P144 requires the account manager role because a substring match could accept 15 years for 5 years. This post hoc check uses identical rankings. It still measures text matches and cannot verify reasoning or interpretation of figures.

| System | First / 60 | Single / 60 | Both / 8 | Total / 68 |
|---|---:|---:|---:|---:|
| RAG2G graph | 24 | 45 | 1 | 46 |
| RAG2G lexical graph | 27 | 43 | 1 | 44 |
| RAG2G hybrid | 24 | 43 | 1 | 44 |
| RAG2G BM25 | 28 | 38 | 0 | 38 |
| Haystack BM25 | 19 | 36 | 1 | 37 |
| Haystack hybrid | 19 | 32 | 0 | 32 |
| LangChain hybrid | 17 | 31 | 0 | 31 |
| Each of the five dense runs | 15 | 27 | 0 | 27 |

Seven questions had no top-five hit in any run on the frozen key. On P164 both graph modes returned passages from both IRS editions but missed the upper phase-in figures. On P167 neither graph mode surfaced the requested French notices for the Arabic comparison. The next experiment should split comparisons into source-specific searches, reserve space for each source and rerank for the requested row or clause. Evaluate that change on fresh questions.

## Scope and reproduction

The [shared runner](../SHARED.md) uses RAG2G parsing for every system. Dense channels share Granite 97m int8 vectors. Similar dense scores are expected. This controls for extraction and embeddings but leaves each framework's native ingestion untested. The suite covers seven external configurations and five RAG2G modes. It excludes hosted systems, generation, fresh OCR, energy and robot hardware. Times are single Windows runs. Each worker had a 2,048 MiB commit cap. Initial shared preparation took 120 seconds and peaked at 367 MiB committed. Search memory excludes that preparation. Backend setup reopens SQLite for RAG2G and builds in-memory structures for others.

Run from the project root with the [comparison dependencies](../requirements-shared.txt) in the separate environment. The existing files are in `audit/pro/files`. Without a mirror the staging script uses local Moroccan files listed in the manifest and downloads the seven publisher files. A changed edition fails hash verification. Use a fresh work directory.

```powershell
$py = ".venv/Scripts/python.exe"
$dir = "bench/compare/professional"
$work = "audit/pro-repeat"
$env:RAG_OCR = "off"
$env:RAG_THREADS = "2"
$env:RAG_EMBED_PARALLEL = "3"
$env:OPENBLAS_NUM_THREADS = "1"
& $py "$dir/stage.py" "$work/files" --mirror audit/pro/files
& $py bench/run_capped.py 2048 -- $py -B bench/compare/prepare_shared.py "$work/files" "$work/index"
& $py bench/compare/shared_suite.py audit/popular/env/Scripts/python.exe $work --reuse-index --questions "$dir/questions.json"
& $py "$dir/check.py" $work
```
