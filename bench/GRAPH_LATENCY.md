# Graph latency on 60 C6 questions

Measured with adaptive ranking, no result cache and the existing shared
385-passage index. Query times exclude engine and graph setup. The first
pass uses each question once. The second pass repeats them with token
and entity caches populated. A hit requires a reference string in a
passage from an expected document. This is a development corpus.

| Normal priority, Windows x64, 512 MiB process commit cap | Full graph | Lexical graph |
|---|---:|---:|
| Setup including loading the saved graph | 1,260 ms | 237 ms |
| First question | 62 ms | 47 ms |
| First pass median / p95 | 24 / 52 ms | 13 / 34 ms |
| Second pass median / p95 | 21 / 30 ms | 8 / 13 ms |
| Mean process CPU time per query on first pass | 30.7 ms | 15.4 ms |
| Peak working set | 314 MiB | 66 MiB |
| Original passage hits in top five | 45/60 | 39/60 |
| Hits including neighboring text | 53/60 | 45/60 |

The original [shared suite](compare/SHARED.md) uses below-normal priority.
There the full graph median moved from 50 to 47 ms, with identical top-five
passages for all questions. Lexical graph reached 24 ms median and 70 ms
p95. The shared scorer uses the upper median and the value at zero-based
index 57 for p95. The standalone probe uses the midpoint median and nearest
rank p95. Do not attribute timing differences across harnesses to code alone.

In a separate normal-priority before/after profile, full graph first-pass
median went from 25.7 to 23.1 ms. Mean process CPU time went from 65.6 to
30.5 ms per query, including first-use dictionary costs. Ranked IDs and
context text matched on all 60 queries. A fresh lexical build with 25
documents and 60 queries used 114 MiB peak working set under a 512 MiB cap.

The CPU-only ARM64 emulator was limited to one CPU and 256 MiB. Lexical
graph peaked at 148 MiB with the same 39 original passage hits. First and
second pass medians were 212 and 143 ms. These figures measure emulation.
They do not predict latency, energy or available control-loop time on a
physical robot. Large collections and simultaneous services require separate tests.

## Reproduce

Use the index produced by [the shared comparison](compare/SHARED.md), or
run `python bench/compare/prepare_shared.py bench/corpus6 audit/graph-index`
on the development machine. Transfer a closed, checkpointed copy of the
index to the target. For this test the `bench/shared` subdirectory is
sufficient. The lexical probe does not need the model.

```sh
python bench/graph_latency.py audit/graph-index --mode lexical_graph
python bench/graph_latency.py audit/graph-index --mode graph
```

On Windows prepend `python bench/run_capped.py 512 --` to each command.
On the robot, run the probe under its intended CPU and RAM limits. The
probe never changes process priority. To rebuild the optional lookup
file after editing the organization lexicon, run
`python bench/compile_lexicon.py`. An incompatible lexicon or stemmer
version triggers the original runtime compilation path.
