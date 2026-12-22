# Adaptive retrieval update

This run measures the five retrieval changes on the same 25 professional files. The original questions, expected answers and context cues are unchanged. We inspected misses while developing the changes, so this is a regression measurement. A fresh blind corpus is needed for independent validation.

| Mode and index | First / 60 | Top five / 68 | Extra context / 68 | Both / 8 | Arabic / 7 | Median / p95 ms | Peak working set MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph before | 26 | 48 | 46 | 1 | 4 | 71 / 138 | 315 |
| Graph updated on original index | 33 | 61 | 58 | 7 | 6 | 86 / 140 | 315 |
| Graph rebuilt | 32 | 63 | 60 | 7 | 6 | 78 / 150 | 315 |
| Lexical graph before | 30 | 48 | 44 | 2 | 3 | 50 / 126 | 77 |
| Lexical graph updated on original index | 38 | 59 | 55 | 6 | 5 | 53 / 129 | 78 |
| Lexical graph rebuilt | 37 | 60 | 56 | 7 | 5 | 49 / 128 | 77 |
| Hybrid before | 26 | 46 | 44 | 1 | 4 | 43 / 88 | 315 |
| Hybrid updated on original index | 33 | 59 | 56 | 6 | 6 | 48 / 100 | 315 |
| Hybrid rebuilt | 31 | 62 | 59 | 6 | 6 | 48 / 98 | 315 |

[Baseline](../README.md) · [Original passages](ranking/RESULTS.md) · [Rebuilt passages](rebuilt/RESULTS.md) · [Rebuilt ranks](rebuilt/ranks.csv) · [C6](c6/RESULTS.md)

The original index has 1,762 passages. Rebuilding produced 1,786 passages in 117 seconds with 368 MiB peak commit under the Windows 2,048 MiB cap. Times are single desktop measurements. The robot's operating system, other processes and power consumption are outside this test. The external systems were not rerun on the changed passages.

The stricter context pass retained both sources on 6/8 comparisons for each graph mode. Standard top-five scoring still missed P104, P126, P150, P159 and P162 on full graph. The original C6 benchmark also showed tradeoffs. Graph top-five hits moved from 45 to 46 and hybrid from 41 to 46 out of 60. First-place hits fell from 31 to 30 and 33 to 32 respectively. Graph cross-language hits fell from 5 to 4 out of 10. No new calibration was fitted.

## Using the changes

Enable **Adaptive ranking** in the web search or pass `adaptive=True` to QueryOptions. Select `lexical_graph` for low search memory. Existing indexes receive query-side improvements immediately after loading the updated code. Rebuild to propagate revised table headers. No production collection was rebuilt in this run.

- Up to four extra keyword searches contribute at most 16 additional candidates. Comparisons use independent title, year, revision or clause probes when recognized. Scores favor representatives from distinct sources. This heuristic cannot guarantee that both sources contain the requested evidence.
- Table chunks carry fiscal periods and spreadsheet column labels across groups. For a unique row, year and equal-width column match, inspect `chunks[].evidence.table_cell`. This is a retrieval hint. Confirm the value in the cited source.
- Arabic probes use the existing concept vocabulary and additional French phrase mappings. This is limited dictionary coverage.
- Matching filename families support years, ISO-style dates and numeric revisions. Latest means the highest matching edition among retrieved candidates. Publication dates inside arbitrary document bodies are not resolved.
- Reranking uses nearby numbers, measurements, quoted phrases and row labels without loading an additional model.

## Reproduction

Use the [original staging and index commands](../README.md) with a fresh directory. Run the following in PowerShell with the directory in `$work`. Use a separate work directory for each trial. The original export is needed to reproduce the ranking-only run.

```powershell
$modes = @("rag2g_graph", "rag2g_lexical_graph", "rag2g_hybrid")
$dir = "bench/compare/professional"
$py = ".venv/Scripts/python.exe"
& $py bench/compare/shared_suite.py audit/popular/env/Scripts/python.exe $work --reuse-index --questions "$dir/questions.json" --systems @modes
& $py "$dir/check.py" $work --systems @modes
```
