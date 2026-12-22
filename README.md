# rag2g: a Graph RAG that runs in 2 GB of RAM

rag2g indexes business files (PDF, DOCX, XLSX, PPTX, TXT/MD, CSV, JSON, HTML, ZIP, OCR output, and with the optional built-in OCR, scanned PDFs and images) into a hybrid keyword + vector + entity-graph index. It then returns cited, ready-to-use context to an LLM agent.

It works in **French, English and Arabic**, including mixed documents and questions asked in one language about documents in another (see [Languages](#languages)).

Everything runs on CPU, in one Python process, with no PyTorch and no LLM inside. Answers are written by the LLM you already use (OpenAI, Anthropic, Google, a local model through Ollama, …).

## New in 0.6.0

Use `lexical_graph` for CPU retrieval without an embedding model. Enable **Adaptive ranking** to search comparisons by source, match dated revisions, expand Arabic queries in French and rank table rows by their labels and periods. Reindex existing tables to carry the improved headers into later passages.

In our [professional document benchmark](https://github.com/MohamedAmsakine17/rag2g/blob/main/bench/compare/professional/update/README.md), lexical graph retrieved matching evidence in the top five for 60 of 68 questions at 77 MiB peak working set. Full graph reached 63 of 68 at 315 MiB. These are CPU retrieval tests on a development set.

## New in 0.5.0

Adaptive search can include nearby passages, distinguish dated editions
and link contact details to a second source. Optional evidence checks can
withhold weak results. The release also adds reference confidence estimates,
Arabic OCR improvements, persistent agent memory, lexical-only operation
and scoped tenant credentials. See the [release notes](https://github.com/MohamedAmsakine17/rag2g/blob/main/CHANGELOG.md)
for evaluation results and upgrade information.

## Get started

```bash
pip install rag2g          # or, from this folder: pip install .
rag2g ui                   # opens the web UI: drop files, search, open the cited page
```
The embedding model (~98 MB) downloads by itself on first run. Data goes to `%LOCALAPPDATA%\rag2g`
(Windows) or `~/.local/share/rag2g`; set `RAG_DATA_DIR` to put it elsewhere.

Three ways to use it:

| | Command | For |
|---|---|---|
| **Web UI** | `rag2g ui` | people: upload files, search, check the source page |
| **MCP server** | `rag2g mcp` | AI agents (Claude, Cursor, Codex…): they search your files and write the answer with citations, see [MCP](#mcp-server-for-ai-agents) |
| **HTTP API** | `rag2g serve` | your own app, see [HTTP API](#6-http-api) |

Docker: `docker run --memory=2g -p 8090:8090 -v rag2g-data:/data medev2002/rag2g`, then open `http://127.0.0.1:8090/` ([Docker Hub](https://hub.docker.com/r/medev2002/rag2g)).

### MCP server (for AI agents)

`rag2g mcp` speaks the Model Context Protocol over stdio, with no extra dependency. Tools:

| Tool | What it does |
|---|---|
| `search` | best passages with file, page, section, `chunk_id`; `alt_queries` for translations; `files` to restrict to some files (`["cv_*"]`); `bridges` for two-step questions |
| `read_document` | passages around a hit (`chunk_id`), or a whole file (`doc_key`): e.g. the contact block of a CV found by its skills |
| `add_files` | index files or folders from disk into a collection |
| `list_collections`, `list_documents`, `overview` | what is indexed; main topics of a collection |

Register it in your client (use the full path to `rag2g` if it is not on `PATH`; `--collection docs` picks a default collection):

```jsonc
// Claude Desktop: claude_desktop_config.json  ·  Cursor: ~/.cursor/mcp.json
{ "mcpServers": { "rag2g": { "command": "rag2g", "args": ["mcp"] } } }
```
```bash
claude mcp add rag2g -- rag2g mcp                       # Claude Code
# Codex: ~/.codex/config.toml ->  [mcp_servers.rag2g]  command = "rag2g"  args = ["mcp"]
# Docker: command "docker", args ["run","-i","--rm","-v","rag2g-data:/data","medev2002/rag2g","python","-m","rag2g","mcp"]
```
Then ask the agent things like *"index C:\\Users\\me\\Documents\\contracts, then tell me who signed the 2025 maintenance contract and their phone number"*.

### Compared with typical local RAG stacks

60 sealed questions (FR/EN/AR) over 25 files. Same rules for all: CPU, 4 threads, hard 2 GB memory cap, top 5, no LLM. Details: `bench/compare/README.md` in the source tree.

| | hit@5 | multi-hop | noisy | tables | Arabic questions | peak RAM | fits in 2 GB |
|---|---|---|---|---|---|---|---|
| **rag2g** | **0.75** | **6/10** | **8/8** | **8/8** | **16/20** | **331 MB** | ✅ |
| LangChain + FAISS + multilingual MiniLM | 0.52 | 1/10 | 4/8 | 5/8 | 9/20 | 1,581 MB | ✅ just (2,011 MB committed) |
| LlamaIndex + BGE-M3 | – | – | – | – | – | – | ❌ crashed under the cap |

rag2g's weaker points in that run:
- indexing is about 3.5× slower than LangChain (entity graph);
- its French questions scored only 12/20.

---

| Measured on this PC (i5-12600K, Windows 10) | Result |
|---|---|
| Serving queries (resident memory) | **~230–270 MB** |
| Ingesting the 26-file corpus | **25 s** (341 chunks, 13.6 chunks/s), peak working set 402 MB |
| 200,000 chunks: insert + graph + all queries under a **hard 2 GB cap** | **438 MB** peak committed (see [Scale](#4-scale)) |
| Docker, `--memory=2g --cpus=2`: ingest the corpus through the API, then query | **541 MiB** cgroup peak (incl. page cache) |
| Query latency p50, graph mode (26 docs / 200k chunks) | ~15–20 ms / 262 ms |
| Retrieval hit@5 / hit@10 on an **untouched** 40-question French test set | **0.70 / 0.82** (v0.1-like setup: 0.62 at k=5) |
| Same on an **untouched** 75-question Arabic / English / cross-lingual test set | **0.65 / 0.76** (English 0.78, Arabic 0.61 @5) |
| Same on a **third untouched** 70-question FR/EN/AR set | **0.70 / 0.81** (Arabic 0.77, cross-lingual 0.57 @5) |
| Same on a **fourth untouched** 84-question set (typos, scans, slides, JSON, ZIP), in Docker `--memory=2g` | **0.81 / 0.86**; with translations 0.81 / **0.90** (see [Fourth test set](#fourth-test-set-v03-final)) |
| **Fifth untouched** 48-question set, **30 multi-hop** (3 contact directories) | multi-hop **0.67** @5 (0.73 with translations), all 0.77 / 0.81. Fixes made after scoring: 0.70 / **0.87** (see [Fifth test set](#fifth-test-set-multi-hop-v031)) |
| Built-in OCR (Tesseract ara+fra+eng) in Docker, `--memory=2g`: 6 scans, 59 pages | **800 MiB** cgroup peak (incl. page cache), ~1–4 s per page |
| Disk per 1,000 chunks at scale | ~3.2 MB (text, FTS, int8 vectors, entities, graph) |

---

## 1. What the research said, and what we kept

The research covered GitHub repos and issues, StackOverflow, papers and model cards, all from 2025–2026. **Reddit blocked automated access**, so practitioner opinion comes from blogs and papers instead of r/LocalLLaMA or r/RAG.

| Question | Finding (source) | Decision |
|---|---|---|
| Use LightRAG, HippoRAG, MS GraphRAG, nano-graphrag? | All need an LLM to *build* the graph (LightRAG's README asks for ~30B locally); none publish RAM figures; default stores sit in RAM (NetworkX, JSON). MS GraphRAG is "largely in maintenance mode". | No framework dependency. Re-implement the LLM-free ideas. |
| Can a graph be built without an LLM? | **LinearRAG** (ICLR 2026): entity↔passage graph via NER + PPR; 0 indexing tokens, beat HippoRAG2 on 2Wiki. **SPRIG** (2025): same idea, measured **300–761 MB** peak. | Entity↔chunk bipartite graph, Personalized PageRank, scipy sparse. LinearRAG is GPL-3.0, so the algorithm is re-implemented here, not imported. |
| Does a graph always help? | GraphRAG-Bench (ICLR 2026): graphs win on multi-hop/summaries; plain RAG + rerank **ties or wins on single-fact lookups**. | Hybrid search is the backbone; the graph is a third signal fused in. |
| Keyword search in French | BM25 scores **0.912** on long French documents (NanoMLDR-fr), above every small dense model (Bekko paper, Jul 2026). | SQLite FTS5 + Snowball French stemming + accent folding, applied identically to documents and queries. |
| Keyword search in Arabic | Light stemmers (Light10, Larkey et al.) are the standard strong baseline for Arabic retrieval, ahead of root stemmers; orthographic normalisation (hamza forms, ta marbuta, alif maqsura, harakat) is required. Snowball's Arabic stemmer keeps "و" before "ال" ("والشبكات" ≠ "الشبكة"). | Own normaliser + Light10, with ambiguous attached و/ب/ل indexed under both readings. |
| Which embedding model? | IBM **granite-embedding-97m-multilingual-r2**: Apache-2.0, official **98 MB int8 ONNX**, strong French scores, fast on CPU. EmbeddingGemma scores higher but has a restrictive licence; jina v3/v5 are non-commercial. | granite-97m-r2 int8 by default; granite-311m-r2 int8 as the quality option. |
| PyTorch? | `import torch` alone costs ~190 MB; sentence-transformers installs 4.8 GB vs 147 MB for ONNX Runtime. | No torch. |
| ONNX Runtime memory | The default arena grew from 206 MB to 5.8 GB on variable-length text (onnxruntime#11627). | Arena and memory pattern off. |
| Vector store | Chroma's HNSW must sit in RAM; Qdrant local mode is "not recommended" above 20k points; LanceDB RSS grew to 42 GB (lance#7242). | **sqlite-vec** int8 vectors in the same SQLite file. |
| Graph library | NetworkX ~426 bytes/edge vs ~8 bytes in CSR. | scipy.sparse CSR, rebuilt lazily from SQLite. |
| Rerankers | Small multilingual rerankers made results **worse** than a good hybrid first stage (Nostrano, Dec 2026). | No reranker by default. |
| Tiny LLMs for triples | A 0.6B triple extractor scored 0.18 entity F1; MiniRAG says graph RAG can become "inoperable" with small LMs. | No local LLM. |

**Measured on this machine, not found in the sources:**

- **OpenBLAS commit.** `import numpy` + `import scipy` *commit* ~1 GB on a 16-thread CPU, because OpenBLAS reserves a buffer per thread. RSS hides this; a hard memory cap exposes it. `rag2g/__init__.py` sets `OPENBLAS_NUM_THREADS=1`, which brings it to 31 MB.
- **Tokenizer load spike.** Loading the 25 MB tokenizer spikes ~250 MB transiently. It is loaded before the ONNX session so the two spikes don't stack.
- **Batched int8 embeddings depend on their batch.** The official int8 ONNX models use *dynamic* quantization: activation scales are computed over the whole input tensor. The same chunk embedded alone and inside a batch of 41 gave vectors with cosine **0.96**. Queries are always embedded alone, so documents now are too, with several runs in flight on one shared session. This one change lifted dense hit@5 from 0.53 to 0.61 on the dev set, and it is also faster (no padding): **7.0 → 16.5 chunks/s**.
- **The embeddings are strongly anisotropic.** The mean of all chunk vectors has norm 0.8–0.9, so raw sign bits carry little information. This matters for any binary quantization; see the removed pre-filter in [Scale](#4-scale).

## 2. How it works

```
INGEST (one file at a time, streamed)
  file ─► parser (page by page / read-only sheets) ─► structure-aware chunks
          │      (never cross a heading; table rows grouped with their header; the short line
          │       just before a table is its caption; "Doc > Section > Caption" context line)
          ├─► embedder: granite int8 ONNX, one text per run, N runs in parallel ─► int8 vector ─► sqlite-vec
          ├─► stemmers (French or English per chunk, Arabic Light10) ─► FTS5 (BM25)
          └─► entity extractor (regex, no LLM) ─► entities + mentions + aliases ─► SQLite
                IDs (17/ARIN/2026 also as 17/2026, EX-007, رقم 45/2026), amounts in any notation
                (2 350 000,00 DH == $2,350,000.00 == ٢٬٣٥٠٬٠٠٠٫٠٠ درهم), dates in FR/EN/AR (15 novembre 2026 ==
                November 15, 2026 == ١٥ نونبر ٢٠٢٦ == 2026-11-15), emails, phones, IBAN, standards, acronyms, names
                aliases: "Société Nord Travaux & Réseaux SARL (SNTR)"  =>  SNTR == Nord Travaux & Réseaux
                         "Salma Benjelloun" / "S. Benjelloun" / "BENJELLOUN Salma"  =>  same person key
                         "Ahmed Bouziane" / "السيد أحمد بوزيان"  =>  same transliteration key

QUERY
  question ─► BM25 top 50 ──────────┐
           ─► vector top 50 ────────┼─► hybrid ─► top chunks seed PageRank
           ─► query entities ───────┤        (exact keys + fuzzy names, one-word names only if written as proper nouns)
               ├─► entity list: chunks that mention an entity the question names exactly
               └─► Personalized PageRank on the entity↔chunk graph ─► graph list
           ─► (optional) the same for each alternative phrasing / translation the caller sends
           ─► weighted score fusion (bm25, dense, graph, entity, cross-language) ─► max 3 chunks per document
               (BM25 weight scaled by how much of the question its best hit matches;
                chunks in another language get keyword evidence from their dense score;
                "which documents mention X?" questions: entity list leads, 1 chunk per document;
                "what are these documents about?" questions: the topic overview is added to the context)
           ─► bridge step (multi-hop, below) may take the last slot ─► top-k + cited context + bridges
```

**Multi-hop without an LLM: the bridge step** (`rag2g/bridge.py`). Example question: *"Quel est le téléphone de la gérante de SNTR ?"*

1. **Answer type.** The words right after the question word say what is asked: *téléphone* → phone. Other cues give an amount, date, e-mail, IBAN, reference or name; *qui* gives a name, and a *combien* question that mentions money gives an amount.
2. **Hop 1.** Every line of the top hybrid chunks is scored against the question's words, using IDF-weighted 6-character stem prefixes under French *and* English rules, so *présidait* matches *Président* and *chairs* matches *chaired*. Short numbers count too, so "lot 3" and "lot 6" differ.
   - Entities on the best lines become **bridges**: "Salma Benjelloun – Gérante" matches *gérante*, so the bridge is Salma Benjelloun.
   - On a long line, or across table cells, each word counts more the closer it is to the entity, and an exact stem counts more than a shared prefix. In "…représentée par son Directeur général M. X, et la société Y, représentée par sa Directrice générale Mme Z", *directrice générale* points to Z, not X.
   - A table row is read cell by cell with its header ("Fonction: Directrice générale | Courriel: …"). A job title glued to a name is cut off ("James Whitfield Regional Sales Director" → James Whitfield).
   - A name broken across a PDF line ("…Ms. Leila" / "Chaouch, and…") is read whole. If a matching line has no entity, the next line is used ("Le Président de la commission" / "M. Hicham EL OUAZZANI").
   - **Signatures and bylines speak for their whole document.** For "who signed X", the last chunks of the top documents are read. A person in the signature block (after "Fait à…", "Signed in…", "حرر ب…", or on a "For the Supplier:" / "Pour le titulaire :" line) matches *signé / signed / وقع*. That person also inherits the words of the line that best describes the document ("l'avis d'attribution définitive"). A short byline naming a person ("Prepared by: S. Larbi", "Chair: …") inherits the same way.
3. **Hop 2.** The chunks that mention a bridge are scored only on the part of the question that hop 1 did not use (*téléphone*, not *gérante*). The score combines lexical cover and dense similarity, plus a bonus when the chunk holds the asked type. That bonus scales with how rare the type is among the candidates, so names, which are everywhere, earn almost none.
   - **Contact directories are scored on the bridge's own row.** One directory chunk lists 20–30 people, so 20–30 e-mails. The row naming the bridge, in any word order ("GARNIER Sophie" for Sophie Garnier), must hold the asked type for the full bonus. A row that repeats the words hop 1 used ("Directrice générale") is preferred.
   - Directory rows with a surname in capitals and two given names ("BEN ACHOUR Mohamed Lamine") are recognised as one person.
4. **The slot.** When top_k ≥ 3, the best *confident* hop-2 chunk that the fusion did not already put in the top k−1 takes the last slot. A chunk is confident if it holds a selective asked type (phone, amount, date, ID…) or covers at least half of the rest of the question.

The response also returns `bridges` (label, type, weight), so an LLM agent can follow a bridge with a second query when one round is not enough. That is how a 3-hop question gets answered.

### Languages

| Layer | French | English | Arabic |
|---|---|---|---|
| Keyword index | Snowball French | Snowball English | normalisation + Light10 light stemmer |
| Language choice | per chunk, from function words, French accents and elisions; tables fall back to the document's language | same | by script, word by word |
| Questions | every word is searched under **both** Latin stems, so a question needs no language tag | same | every reading of an attached و / ب / ل |
| Entities | French number, date and phone formats | `$1,250,000.00`, `January 12, 2026`, `03/25/2026` (US order when unambiguous), `+1 (555) 123-4567`, Ltd/LLC/PLC | Arabic-Indic digits, Maghreb and Mashriq month names, names after السيد / المهندسة…, companies after شركة / مؤسسة… |
| Multi-hop cues | quel, combien, qui… | what, how much, who, when… | ما، كم، من، متى… |

Arabic normalisation folds أ إ آ ٱ → ا, ة → ه, ى → ي, removes harakat and tatweel, and maps ٠–٩ / ۰–۹ to 0–9, identically for documents, questions and entity keys. Words with an attached و / ب / ل are indexed under both readings: "وزارة" is a word, "وتاريخ" is "and date".

**Questions in one language, answers in another.** A passage in another language cannot share the question's words, so its missing keyword score is not evidence against it. Such passages receive keyword evidence equal to 0.8 × their dense score. That is scaled by how plausible a foreign-language answer is in this collection: the share of chunks in other languages, saturating at 20%. A French question over a French archive with two Arabic pages is left alone.

Bilingual passages are tagged `mixed` and never get this boost, since they can match either way. On the multilingual dev set this took cross-lingual hit@5 from 0.60 to 0.73. For the rest, the caller can send `altQueries`: translations of the question from its own LLM.
- **Keywords only, in their own language.** A translation into language L searches the keyword index, and only chunks written in L (or mixed) take its scores. Text in the question's own language is better judged by the question itself. The multilingual embedder already crosses languages, so alts do not search vectors (`alt_dense=False`).
- **The keyword confidence is the best of the question's and its alts'.** An Arabic question over French text matches few keywords, so its own confidence is low; a French alt that matches well vouches for the keyword list.
- **Send them freely.** Measured on the multilingual dev set, with my translations of every question into the two other languages:

| Who gets `altQueries` | All @5 | Cross-lingual hit@5 / MRR | Multi-hop @5 |
|---|---|---|---|
| nobody | 0.793 | 0.73 / 0.54 | 0.62 |
| every question (keywords only, the default) | **0.815** | 0.73 / **0.65** | **0.75** |
| every question, also searching vectors (`alt_dense`) | 0.726 | 0.73 | 0.62 (semantic 0.88 → 0.50) |

Translations move cross-lingual answers up (rank 3 → 1, 2 → 1) more often than they move them into the top 5. The remaining misses are also missed by the translated question on its own. On the third test set's 14 cross-lingual questions (defaults chosen on dev), translations gave hit@5 8 → 9, hit@10 10 → 11 and MRR 0.47 → 0.57.

**Names written without a cue.** Arabic has no capital letters, so a bare name ("حضر الاجتماع أحمد بوزيان") is found by looking its 2–3-word spans up among the names the collection already knows from titled mentions ("السيد أحمد بوزيان"). Questions get the same lookup, so "ما هو هاتف أحمد بوزيان" or "ahmed bouziane phone" link the entity.

**Translated names.** A line or table row holding one Latin and one Arabic name of the same kind links the two, e.g. "Atlas Grands Travaux S.A. / شركة الأطلس للأشغال الكبرى" or "BOUZIANE Ahmed | السيد أحمد بوزيان".

**Translated company names, anywhere.** Company names are translated, not transliterated, so each organisation name also gets a **concept key** (`rag2g/concepts.py`):
- **Common words** map through a trilingual lexicon of the words organisation names are made of (`rag2g/data/org_lexicon.tsv`: 993 concepts, written by an independent agent that never saw the test sets).
- **Proper nouns** keep their consonant skeleton.
- **Ignored:** word order, connectors, legal forms and generic "company" words.
- **Example:** "Blue Valley Water Company", "Compagnie des Eaux de la Vallée Bleue" and "شركة مياه الوادي الأزرق" all become `concept:blue valley water`, and "Oasis Development Fund" = "صندوق الواحة للتنمية" = "Fonds de développement Oasis".
- **When a key is made:** only when every word is resolved and at least one comes from the lexicon. Person names never get one ("سلمى" is a name here, not "peace").
- **Bare mentions:** questions and untitled Arabic mentions are looked up by their 2–6-word spans.
- **Gap:** a romanised word does not meet its translation ("Chergui" ≠ "الشرقي" = east).

**Names across scripts.** Person names get a consonant-skeleton key that Arabic and Latin spellings share. Vowels, و ي ا ع, the article and doubled letters are dropped, and sound classes are merged (ش/ch/sh → s, ق/q/k → k, ح/ه/h → h, ث/th → t). So "Ahmed Bouziane" and "أحمد بوزيان" become the same graph node (`xlit:bzn hmd`), as do "EL OUAZZANI Idriss" and "إدريس الوزاني". Company names are usually *translated*, not transliterated ("Blue Rose" / "الورد الأزرق"), and are not linked this way.

**Arabic PDFs.** There are two broken encodings in the wild, and both are repaired:
- **Visual order** (doc 10 of the first test corpus): MuPDF reverses Arabic-Indic digit runs and spaced numbers, and expanding lam-alef ligatures swaps their letters.
- **Logical order with each bidi run as its own "line"**: numbers inside an Arabic line, e.g. a phone `+212 5 37 88 14 35`, come out one group per line. Runs that touch on the same baseline are glued back; separate layout items keep a gap and stay apart, so French PDFs parse exactly as before.

Arabic table cells, which come out in visual order, are flipped when word-shape evidence says so: the article starts words, and ة / ى end them.

### Messy questions

People type fast. Three things keep a sloppy question from missing:
- **Typos.** A question word found nowhere in the index ("contrcat", "Northwnd", "exécutoin") is matched to index terms within one edit (two for long words), or to a stem that equals the start of the word.
  - A correction counts only if the vector search, which typos barely disturb, has that term in its top 20 passages. Without this check, most "corrections" turned legitimate words that the corpus just doesn't use into unrelated ones ("talks" → "tank").
  - On dev questions with two swapped-letter typos each, French dev went from 0.737 to 0.763 and the other sets stayed level. Clean questions are unchanged.
- **Codes typed in lowercase** ("ex-007", "inv-1295") are also tried in capitals, and match only codes the collection already knows.
- **Lowercase or bare names** are looked up among the names the collection knows (see "Names written without a cue" above).
- **Accents** are folded in the index, so "realise" and "réalisé" search the same words. Questions without accents still lose a little on the vector side.

**Doc-set questions follow aliases.** "Which documents mention Hydraulique du Nord Réseaux?" also lists the files that only say "HNR", or that write the name in another script. On the multilingual dev set, doc-set recall went from 0.92 to 0.97.

### Scans and images: olmOCR first, Tesseract as fallback

**Order of preference:**
1. **olmOCR first.** It is the better OCR, especially for Arabic-Indic digits, photos and stamps. It is a 7B vision model that needs a GPU, so it runs outside rag2g, which indexes its output directly:
   - olmOCR service JSON (`{"markdown": ...}` or `{"pages": [...]}`);
   - olmOCR's native records (`{"text": ..., "attributes": {"pdf_page_numbers": ...}}`, `.json` or `.jsonl`), with page numbers kept;
   - plain Markdown.
2. **Tesseract inside rag2g as the fallback,** for scans that arrive without any OCR text.

**How a caller follows that order:**
- **Scans going to olmOCR:** upload them with `ocr=false` (CLI `--no-ocr`). rag2g skips Tesseract and reports the pages in `pages_without_text`. Send olmOCR's output when it is ready, with the same `doc_key`.
- **Scans read by Tesseract:** they are tagged `"ocr": "tesseract"` in their metadata (see `GET .../documents`). Re-sending olmOCR's output with the same `doc_key` replaces them atomically.

**The built-in fallback:** when the `tesseract` binary is present, rag2g reads text that only exists as pixels. The Docker image installs it with the Arabic, French and English models; build with `--build-arg OCR=0` to leave it out (~150 MB).
- **Scanned PDF pages**: a page with an image and fewer than 40 characters of text is rendered at 300 dpi in greyscale and OCR'd. Pages with a real text layer never go through OCR, so native PDFs parse exactly as before.
- **Images**: `.png .jpg .jpeg .tif .tiff .bmp`, one page per frame, so multi-page fax TIFFs work.
- Tesseract runs as a separate process, one page at a time, with one thread. Its memory (~100–150 MB) is never added to the service's, and a crash or timeout (180 s) loses one page, not the service.
- The ingest result reports `pages_ocr`. Without Tesseract, or with `RAG_OCR=off`, scanned pages are counted in `pages_without_text` as before, for OCR upstream.

Measured in the container under `--memory=2g`, on six real-world scans (59 pages: a bilingual FR/AR certificate, a phone photo, a 3-page fax, scanned tables, a 45-page scan, an app screenshot):
- the cgroup peaked at 800 MiB, page cache included;
- OCR took 0.7–4 s per page;
- French, Arabic, fax and screenshot questions all returned the right document first.

Quality is that of Tesseract: good on clean print, poor on photos, handwriting, stamps and Arabic-Indic digits (see [limits](#8-known-limits-and-roadmap)). olmOCR output remains the better input when it exists.

**Storage.** One folder per tenant and collection: `data/<tenant>/<collection>/index.sqlite` holds documents, chunks, FTS5, vectors, entities, mentions and aliases. `graph/*.npz` holds the derived graph, rebuilt lazily after writes; the cache key includes the build-rules version.

**Why RAM stays flat.** Data lives in SQLite, not in Python objects. The OS page cache (reclaimable) holds hot pages; SQLite's own cache is capped at 32 MB and mmap at 128 MB.

**Fusion.** Each signal's scores are min-max normalised, then combined as a weighted sum. Rank-only fusion (RRF) was tried first: it dropped exact-ID hits that topped BM25 by a wide margin but were absent from the vector list.

## 3. Evaluation

Corpus: 26 real-world business files (tender CPS/BPU, CVs, minutes, letters, a 45-page inventory, a ZIP pack, a DOCX). Native files go through our parsers; scans come in as olmOCR output.

**Three question sets.** v0.1 was tuned and scored on the same 38 questions, so its numbers were optimistic.

| Set | Questions | Written by | Use |
|---|---|---|---|
| `bench/questions.json` | 38 | the developer | development |
| `bench/questions_heldout.json` | 45 | an independent agent that never saw the code or the first set | held out for one run, then used for development (it exposed overfitting) |
| `bench/questions_test2.json` | 40 | a second independent agent | **final test: scored once, never tuned on** |

The questions cover four kinds:
- **lookup:** exact IDs and values;
- **semantic:** paraphrases with no shared keywords;
- **multi-hop:** the answer chunk does not contain the entity named in the question; test2 has ten 2-hop and five 3-hop questions;
- **doc-set:** "which documents mention X", scored as document recall@10.

Scores are hit@5 / MRR.

**Final test (test2, 40 questions, untouched):**

| Mode | Lookup | Semantic | Multi-hop | Doc-set | **All @5** |
|---|---|---|---|---|---|
| bm25 | 0.88 / 0.79 | 0.17 / 0.17 | 0.87 / 0.40 | 1.00 | 0.68 |
| dense | 0.75 / 0.48 | 0.42 / 0.30 | 0.67 / 0.36 | 0.23 | 0.55 |
| hybrid | 0.88 / 0.70 | 0.42 / 0.29 | 0.60 / 0.42 | 1.00 | 0.65 |
| **graph** (default) | **0.88 / 0.79** | 0.42 / 0.28 | **0.73 / 0.50** | **1.00** | **0.70** (k=10: **0.82**) |
| graph, v0.2 before multilingual work | 0.88 / 0.79 | 0.33 / 0.21 | 0.73 / 0.44 | 1.00 | 0.68 (k=10: 0.78) |
| graph, v0.1-like setup* | 0.88 / 0.63 | 0.33 / 0.27 | 0.60 / 0.33 | 1.00 | 0.62 |
| graph, granite-311m-r2 (v0.2 code) | 0.88 / 0.79 | 0.42 / 0.31 | 0.80 / 0.47 | 1.00 | 0.72 |

\* The v0.1-era index (batched embeddings, no table captions), queried with the entity list and the bridge slot switched off.

test2 was scored a second time, once, after the multilingual work, which was tuned on the dev sets only. It rose from 0.68 to 0.70 @5 and from 0.78 to 0.82 @10, so the language changes cost French nothing.

**All three sets, graph mode @5, default model:**

| Set | v0.1-like | Now |
|---|---|---|
| dev (38) | 0.81 | 0.95 |
| held-out (45) | 0.70 | 0.78 |
| **test2 (40)** | **0.62** | **0.70** |

What these numbers mean, honestly:
- **The gain that survives on unseen questions is about +6 points** (0.62 → 0.68 at k=5), mostly in multi-hop (0.60 → 0.73) and lookup ranking (MRR 0.63 → 0.79). Dev gained 14 points; most of that difference is overfitting, which is why the held-out and test sets exist.
- **Ablations on test2:**
  - The exact-entity list is worth +0.06 on multi-hop and +0.04 on doc-set.
  - The bridge slot changed nothing on test2. It helped on dev (+0.25) and on held-out (+0.06), so it is kept, but its general value is unproven.
- **Semantic paraphrase is the weakest category** (0.33 @5, 0.50 @10). The larger granite-311m-r2 helps (0.42) at 3.3× the ingestion time and ~670 MB peak.
- **The fusion still under-uses the best signal per question type.** On test2, BM25 alone beats it on multi-hop (0.87 vs 0.73 @5). Two query-type-aware rules are in:
  - BM25's weight shrinks when its best hit matches little of the question;
  - "which documents…" questions are led by the entity list.

  A general classifier that lets dense lead on paraphrases was not found without overfitting the dev sets.
- **Use k=8–10 for LLM context.** At k=10, test2 multi-hop reaches 0.87 and overall 0.78, and the context stays within `maxContextChars`.

### Arabic, English and cross-lingual

Corpus: `bench/ml_corpus`, 28 fictional files about one water programme, written by an independent agent:
- 10 English, 10 Arabic, 4 French and 4 mixed Arabic+French / Arabic+English files;
- md, txt, docx, html, xlsx, csv and pdf, including Arabic PDFs;
- Arabic-Indic digits, harakat, tatweel, Maghreb and Mashriq month names, and deliberate spelling variants (أحمد / احمد, القادري / القادرى).

The same agent wrote 45 dev and 75 test questions. Cross-lingual questions are asked in one language with the answer in another.

**Final test (75 questions, untouched), hit@5 / MRR:**

| Mode | Lookup | Semantic | Multi-hop | Cross-lingual | Doc-set | **All @5** | Arabic | English | French→other |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 1.00 / 0.89 | 0.60 / 0.46 | 0.36 / 0.25 | 0.12 / 0.04 | 0.68 | 0.48 | 0.51 | 0.55 | 0.11 |
| dense | 0.80 / 0.50 | 0.73 / 0.66 | 0.43 / 0.21 | 0.52 / 0.33 | 0.62 | 0.61 | 0.62 | 0.67 | 0.33 |
| hybrid | 1.00 / 0.82 | 0.73 / 0.62 | 0.36 / 0.25 | 0.52 / 0.21 | 0.81 | 0.65 | 0.61 | 0.78 | 0.33 |
| **graph** | **1.00 / 0.78** | **0.80 / 0.58** | **0.43 / 0.25** | 0.44 / 0.22 | **0.81** | **0.65** (k=10: **0.76**) | 0.61 | 0.78 | 0.33 |

The dev set scored 0.77 @5, so part of what was tuned there did not carry over. Honest reading:
- **Within one language it works.** English and Arabic lookups score 1.00, semantic 0.80.
- **Multi-hop** is 0.43 @5 and 0.71 @10. The chains here often cross languages: the bridge is found in an English contract, the answer sits in a French or Arabic file.
- **Cross-lingual questions depend on the embedding model.** Keyword search cannot match "cement" to "ciment" to "الإسمنت". In graph mode the same-language keyword hits push the answer down (0.44 vs 0.52 for dense alone; 0.60 @10). Use k=10 for such corpora; query translation by the agent's LLM is the real fix.
- What fixed what on the dev set (graph @5):
  - Arabic PDF repair and the multilingual extractor: 0.69;
  - caps-first and transliterated names with the title-case filter: multi-hop 0.25 → 0.62, all 0.75;
  - doc-set intent and max-normalised entity list: 0.77.

Memory and speed are the same as for French: the 28 files ingest in 8 s with a 329 MB peak working set, and graph queries take ~17 ms.

### Third test set, after the last round of work

The ML test above was spent, so the last round of work (cross-language evidence, bare and lowercase names, translated company names, `altQueries`, the topic overview, doc-set intent) had nothing honest left to measure on. A third independent agent wrote a new corpus and questions that nobody tuned on: `bench/corpus3`, 24 files about a fictional regional hospital network.
- 8 French, 6 English, 6 Arabic and 4 bilingual files; docx, pdf (2 Arabic, 1 bilingual), md, txt, html, xlsx, csv.
- Names spelt differently between files (Leila / Layla Tazi, Youssef El Amrani / Yousef Al-Amrani), surnames in capitals first, companies named in Arabic in some files and in English or French in others, Arabic-Indic digits.
- 70 questions, 14 per category, asked in French (25), English (23) and Arabic (22).

**Scored once, hit@5 / MRR:**

| Mode | Lookup | Semantic | Multi-hop | Cross-lingual | Doc-set | **All @5** | **All @10** | Arabic | English | French |
|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.93 / 0.80 | 0.71 / 0.58 | 0.29 / 0.10 | 0.07 / 0.07 | 0.68 | 0.54 | 0.61 | 0.57 | 0.44 | 0.59 |
| dense | 0.93 / 0.79 | 0.71 / 0.55 | 0.36 / 0.18 | **0.64** / 0.50 | 0.65 | 0.66 | 0.74 | 0.60 | 0.65 | **0.72** |
| hybrid | 0.93 / 0.82 | 0.71 / 0.58 | 0.43 / 0.18 | **0.64** / 0.41 | 0.75 | 0.69 | 0.75 | 0.74 | 0.62 | **0.72** |
| **graph** | 0.93 / 0.76 | 0.71 / 0.58 | **0.50** / 0.21 | 0.57 / 0.47 | **0.79** | **0.70** | **0.81** | **0.77** | **0.66** | 0.68 |

At k=10, graph mode reaches lookup 1.00, multi-hop 0.79 and cross-lingual 0.71. Compared with the ML test, Arabic rose from 0.61 to 0.77 and cross-lingual from 0.44 to 0.57. These are different corpora, so the comparison is indicative only.

The 21 graph misses at k=5 fall into three groups:
- **Right document, wrong chunk (11).** The answer is in a retrieved file but in a chunk ranked 6th or lower. At k=10 most of them are found.
- **Doc-set lists that miss files in the other script (10 questions).** A Latin name such as "Blue Cedar" or "Nimbus" is not linked to an Arabic file that writes it only as الأرز الأزرق / نيمبوس, unless a bilingual line pairs the two names somewhere. Person names cross scripts better, because they get a transliteration key.
- **The second hop to a contact directory (5).** For example, "the email of the coordinator named in the grant agreement". The first hop is found and the name is in `bridges`, but the directory row ranks lower. One more query by the agent, using the name in `bridges`, answers these.

Graph mode is slightly behind dense search on cross-lingual questions (0.57 vs 0.64 @5): same-language keyword hits still push some answers down. Translations in `altQueries` written by the agent's LLM raise it to 9/14 @5 and 11/14 @10 (see [Languages](#languages)).

### Fourth test set (v0.3 final)

All three earlier test sets had been used, so a fourth independent agent wrote `bench/corpus4`: 26 files about a fictional tramway authority.
- 8 French, 6 English, 6 Arabic and 3 bilingual files; pdf (2 Arabic), docx, xlsx, **pptx, json, zip**, csv, html, md, txt.
- **3 scans**: an image-only PDF, a JPEG letter, and a 2-page French/Arabic TIFF, rasterised with slight rotation and noise.
- Organisations named in Arabic in some files and in French or English in others; people spelt several ways.

It also wrote 84 questions, including a new **noisy** category (typos, missing accents, lowercase names, Arabic spelling variants), and its own translations of every question for `altQueries`.

The lexicon above was written by a separate agent that never saw this set. I did see this set's organisation names in the corpus agent's report, which is why I did not write the lexicon myself.

**Scored once, in the Docker image under `--memory=2g --cpus=2`**, with the scans OCR'd by the built-in Tesseract. Hit@5 / MRR:

| Mode | Lookup | Semantic | Multi-hop | Cross-lingual | Noisy | Doc-set | **All @5** | **All @10** | Arabic | English | French |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.93 / 0.89 | 0.79 / 0.58 | 0.29 / 0.18 | 0.14 / 0.03 | 0.93 / 0.61 | 0.56 | 0.61 | 0.69 | 0.64 | 0.52 | 0.66 |
| dense | 0.79 / 0.67 | 0.79 / 0.62 | 0.36 / 0.08 | 0.71 / 0.46 | 0.71 / 0.57 | 0.59 | 0.66 | 0.75 | 0.66 | 0.63 | 0.68 |
| hybrid | 0.93 / 0.80 | 0.79 / 0.59 | 0.43 / 0.12 | 0.79 / 0.45 | 0.93 / 0.58 | 0.76 | 0.77 | 0.82 | 0.81 | 0.77 | 0.73 |
| **graph** | 0.93 / 0.73 | **0.86** / 0.70 | **0.50** / 0.13 | **0.79** / 0.45 | **0.93** / 0.57 | **0.85** | **0.81** | **0.86** | **0.86** | **0.79** | **0.77** |
| graph + translations | 0.93 / 0.73 | 0.79 / 0.65 | 0.57 / 0.19 | 0.79 / **0.58** | 0.93 / 0.55 | **0.87** | **0.81** | **0.90** | 0.83 | 0.83 | 0.78 |

At k=10, graph mode with translations gets multi-hop to 0.86, cross-lingual to 0.86 and noisy to 1.00.

The 26 files ingest in 19 s, including OCR of the 3 scans. The container peaked at 848 MiB (page cache and OCR included), and graph queries take ~17 ms.

What still fails at k=5 (graph):
- **The second hop into a contact directory (6 multi-hop questions).** The directory comes up, or ranks 5th, but not the right row. This is the main remaining weakness.
- **Doc-set lists (7 questions) miss 1–4 files each.** These are mostly files that name the entity only in another script, or only inside a spreadsheet or a scan.
- **Right document, wrong chunk (7).** Most are found at k=10.
- **Scans: 3 of 5 scan-only questions found.** One miss is the right scan with the wrong chunk. The other is an Arabic question whose answer is only in the French scan.

Reproduce (needs Tesseract for the scans, hence Docker):
```
docker run --rm --memory=2g --cpus=2 -v "<repo>/bench:/app/bench:ro" rag2g:dev sh -c \
  "python bench/ingest_corpus.py c4 && python bench/evaluate.py c4 5 --questions=bench/questions_c4_test.json \
   && python bench/evaluate.py c4 10 graph --questions=bench/questions_c4_test.json --alts=bench/questions_c4_alts.json"
```

### Fifth test set (multi-hop, v0.3.1)

The fourth set showed that the second hop into a contact directory was the main weakness. A fifth independent agent wrote `bench/corpus5`: 18 files about a fictional university-hospital building project and its research grants.
- **3 contact directories in different shapes:** a 27-person bilingual xlsx, a supplier CSV, and a "Points de contact" table inside a Word file. Some people appear in two of them.
- People named by role in running text, signature blocks, bylines and committee minutes, often in another form than in the directories: initial + surname, Arabic script only, another transliteration, a name broken across PDF lines.
- 48 questions: **30 multi-hop** (22 two-hop, 8 three-hop; 20 end in an e-mail or phone number), 10 lookup and 8 semantic as regression checks. A third are asked in another language than the documents that hold the facts.

**Scored once with the code frozen**, graph mode, hit@5. The v0.3 bridge code ran on the same index:

| Code | Multi-hop | All | With translations: multi-hop | All |
|---|---|---|---|---|
| v0.3 | 0.63 (19/30) | 0.75 | 0.70 | 0.79 |
| **v0.3.1, sealed** | **0.67 (20/30)** | **0.77** | **0.73** | **0.81** |

The honest gain on unseen questions is therefore small: +1 question, with or without translations. Lookup (1.00) and semantic (0.88) did not move.

The set was then used for diagnosis, so the numbers below are **not** sealed:
- 4 misses reached the right directory but the wrong chunk, or never found the person. Two causes were general: initials ("S. Larbi") were not treated as a person's name, and the "Prepared by" byline did not inherit the document's description.
- Matching hop-1 lines with the translations (`alt_bridge`), rejected in v0.3, now helped (+3) and changed nothing on the other sets, so it is on.

| Multi-hop hit@5, same local indexes | v0.3 | v0.3.1 | v0.3.1 with translations |
|---|---|---|---|
| Fifth set (30) | 0.63 | 0.70 | **0.87** |
| Fourth set (14; scans not OCR'd locally) | 0.57 | **0.79** | **0.86** |
| Third set (14) | 0.50 | 0.57 | 0.57 |
| ML dev (8) | 0.62 | **0.75** | 0.62 |
| French dev (8) / held-out (18) | 1.00 / 0.72 | 1.00 / 0.72 | – |

Whole sets with no translations: ML dev 0.798 → **0.820**, French dev 0.947 and held-out 0.778 unchanged, fourth set 0.78 → 0.81 locally. With translations, ML dev drops 0.798 → 0.775, from one multi-hop question that now ties between two signatories. Graph queries take 23 ms p50 on these corpora, and 302 ms p50 / ~540 ms max at 200k chunks (285 / ~550 before).

Reproduce:
```
python bench/ingest_corpus.py c5          # collections named c5* use bench/corpus5
python bench/evaluate.py c5 5 graph --questions=bench/questions_c5_test.json
python bench/evaluate.py c5 5 graph --questions=bench/questions_c5_test.json --alts=bench/questions_c5_alts.json
```

Reproduce the third set:
```
python bench/ingest_corpus.py c3          # collections named c3* use bench/corpus3
python bench/evaluate.py c3 5 --questions=bench/questions_c3_test.json
python bench/ingest_corpus.py ml          # collections named ml* use bench/ml_corpus
python bench/evaluate.py ml 5 --questions=bench/questions_ml_test.json
python bench/ingest_corpus.py dev
python bench/evaluate.py dev 5 bm25 dense hybrid graph --questions=bench/questions_test2.json
python bench/evaluate.py dev 5 graph --bridge_slot=0 --w_entity=0       # ablations: any QueryOptions field
python bench/run_capped.py 1024 -- <absolute path to python> bench/ingest_corpus.py dev   # hard memory cap
```

## 4. Scale

`bench/scale_test.py` inserts N synthetic chunks. The text is sampled from the corpus plus unique IDs, companies and amounts, which grows the graph realistically.

The vectors are **mixes of two real chunk embeddings plus noise**, so the vector space is clustered like real data. That makes binary-vs-exact recall meaningful; v0.1 used random vectors. Queries use the real embedder and the 83 dev and held-out questions. Ingestion speed is not part of this test.

Results at **200,000 chunks** (400 docs, 422k entities, 3.7M graph edges, 653 MB on disk). The whole run is **under a hard 2048 MB cap** (Windows Job Object):

| Phase | Memory | Time |
|---|---|---|
| Inserting 200k chunks | RSS **flat at 267–269 MB** from 20k to 200k chunks | 299 s (synthetic vectors, regex extraction included) |
| Graph build | 469 MB peak working set | 5–7 s |
| Insert + graph + all query modes | **peak committed 438 MB**; graph + queries alone: 421 MB | exit 0 |

Query latency at 200k chunks:

| Mode | p50 | max |
|---|---|---|
| bm25 | 15 ms | 202 ms |
| dense | 147 ms | 274 ms |
| hybrid | 159 ms | 293 ms |
| graph (with entity list + bridge step) | **262 ms** | 420 ms |

The first 200k run measured graph p50 at 1,087 ms. The bridge step was letting entities mentioned in up to 2% of the corpus (4,000 chunks) through, and was re-stemming ~1,800 hop-2 candidates per query. Two changes fixed it:
- bridge entities are capped at 50 mentions, with at most 300 hop-2 candidates;
- token stemming is cached.

Neither change affects the small corpus: the three question sets give identical scores.

**Tried and removed in the last round** (each measured on the dev sets only):

| Idea | Result | Decision |
|---|---|---|
| Cross-encoder reranker (gte-multilingual-reranker-base, int8 ONNX, 341 MB) | Reordering the top 20 gained +1, +2 and +1 questions on the three dev sets. It costs ~70 ms per passage (~1.5 s per query on 2 threads) and ~600 MB of RAM. | Not worth a third of the memory budget |
| Boost for candidates holding the asked type (phone, amount…) | Lower at every weight: ML multi-hop 0.62 → 0.50, French semantic 0.88 → 0.82 | Removed |
| Matching multi-hop lines with the translations too | v0.3: multi-hop 0.75 → 0.50. After the v0.3.1 hop-1 changes: fifth set +3 multi-hop questions, other sets unchanged | **On** since v0.3.1 (`alt_bridge`) |
| Boosting people as bridges for e-mail / phone questions, penalising document codes | No measurable effect on any multi-hop set | Removed (v0.3.1) |
| Folding accents before stemming | Accent-less questions hit the same stems, but nothing measurable was gained, and one held-out question was lost | Reverted |
| Matching company names across scripts by embedding their labels | Cosines cluster at 0.73–0.85; "نورثفيلد التجاري" (Northfield Commercial) is a mutual best match for "Northwind" | Replaced by concept keys |

**Tried and removed: a 1-bit vector pre-filter.** It used sign codes centred on the collection mean, a hamming scan in sqlite-vec, then int8 rescoring. At 200k it reached a recall of only 0.34 against exact search, and was **not faster** (87 vs 129 ms). sqlite-vec's brute-force scan is dominated by per-row overhead, not distance arithmetic, so 8× smaller vectors buy nothing.

**Re-measured after the multilingual work** on the same 200k collection, under the same hard 2 GB cap, with the 83 dev and held-out questions:
- query p50 / max: bm25 24 / 193 ms, hybrid 171 / 367 ms, graph 275 / 532 ms. After the v0.3 final round, re-measured: hybrid 179 / 368 ms, graph 285 / ~550 ms. Typo checks cost 10–80 ms, only for questions with words absent from the index;
- the first question with a detectable language counted the chunks per language by reading every chunk row: up to 7.5 s on a cold 200k collection. An index on the language column made it an index-only count of 28 ms;
- peak committed memory: 327 MB;
- the topic overview: 21.6 s once, then cached, 369 MB peak committed.

Query terms found in more than half of the chunks ("2026" in a tender archive) are now left out of the FTS query above 2,000 chunks. BM25 gives them zero weight anyway, but scanning their postings cost ~90 ms each at 200k.

How the system scales:
- **RAM stays flat** as the corpus grows: data stays in SQLite and the OS page cache.
- **Query time grows linearly.** Vector search is an exact int8 scan, about 0.7 ms per 1,000 chunks, so ~0.7 s at 1M chunks. That is acceptable next to LLM generation time.
- **The graph is rebuilt in full** after writes. Its transient peak grows by about 1 KB per edge.
- **Practical ceiling inside 2 GB: about 1M chunks per collection.** Typical collections (one per agent, team or project) are far below that.
- Beyond that, the next steps are:
  - a real ANN index (sqlite-vec's DiskANN is still pre-release);
  - incremental graph updates.

## 5. Quick start

```bash
pip install .                                          # from this folder (or: pip install -r requirements.txt)
rag2g download-model                                   # optional: ~98 MB, resumable; else on first run

rag2g ingest --collection docs ./my_folder
rag2g query  --collection docs "Quel est le montant du marché 17/ARIN/2026 ?"
rag2g query  --collection docs "who knows Kubernetes?" --files "cv_*"   # only some files
rag2g serve  --port 8090                               # HTTP API + web UI, one worker
rag2g mcp                                              # MCP server on stdio
```
In a source checkout, `python -m rag2g …` works the same and keeps data in `./data`, models in `./models`.

**Web UI.** Open `http://127.0.0.1:8090/` once the server runs:
- **Upload.** Drag and drop files, or a ZIP of a folder. Each file shows upload progress, then its pages, passages, entities and OCR'd pages once indexed.
- **Search.** One bar for French, English or Arabic questions. Pick the mode (Graph, Hybrid, Keyword, Semantic) and the number of results. Optionally add other phrasings or translations of the question.
- **Results.** Each passage comes with:
  - its file, page and section;
  - the query words highlighted, accent- and Arabic-insensitive;
  - which signals found it, with their rank;
  - its entities, which can be clicked to search them.
- **"How the answer was found".** A small graph from the question, through the entities it names and the people or organisations found by multi-hop, to the files.
- **Source viewer.** Opens the cited PDF page as an image with the passage highlighted on it. The server renders the page with PyMuPDF, so no PDF viewer is needed. Images and text files open as they are; Office files can be downloaded.
- **Topics.** Before the first search, the collection's main topics are listed (from `/overview`).
- **Links.** `/?col=docs&q=…&open=1` runs a search on load and opens the source of result #1. `/?tenant=bench` browses another tenant.

To make this possible, uploads through the API keep a copy of the original file next to the index (`<collection>/files/`). The copy is on disk only; `RAG_KEEP_FILES=0` turns it off. Files indexed from the command line have no copy, so their results show the passage only.

Docker, sized for `--memory=2g`. The image is on Docker Hub as [`medev2002/rag2g`](https://hub.docker.com/r/medev2002/rag2g):
```bash
docker run --memory=2g -p 8090:8090 -v rag2g-data:/data -e RAG_SERVICE_TOKEN=change-me medev2002/rag2g
# or build it yourself from this folder:
docker build -t rag2g . && docker run --memory=2g -p 8090:8090 -v rag2g-data:/data rag2g
```
Validated on 2026-12-20 with `--memory=2g --cpus=2`. The image is a 333 MB download (1.26 GB unpacked), model and Tesseract OCR included, and runs as non-root uid 10001.

| Step | Result |
|---|---|
| Idle after start | 341 MiB |
| Whole 26-file corpus uploaded through the API | 41 s (the 45-page inventory alone: 25 s) |
| cgroup memory peak during ingest and queries (anonymous + page cache) | **541 MiB**; process peak 537 MB |
| After ingest | anonymous 246 MiB + page cache 72 MiB |
| Query latency | 16–24 ms |
| Request without the token | 401 |

Re-validated after the multilingual work, with the same limits. Six Arabic, English, French and mixed files (two Arabic PDFs, a bilingual XLSX) were uploaded, then queried in Arabic and English: the answers were correct, process peak 491 MB, 290 MiB afterwards, 14–36 ms per query.

The Linux container shows ~100 MB more idle memory than Windows (glibc arenas, ONNX Runtime build), still a quarter of the limit.

## 6. HTTP API

Every `/v1/*` call carries two headers:
- `Authorization: Bearer <RAG_SERVICE_TOKEN>` when the token is set.
- `X-Tenant-Id: <tenant>`. Each tenant gets its own data folder.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status, RSS, peak, model |
| POST | `/v1/collections/{c}/documents` | multipart `file`, optional `doc_key`, `metadata` (JSON), `force`. Same `doc_key` replaces atomically; identical content returns `unchanged`. Form field `ocr` (default `true`): `false` skips the built-in Tesseract, so scans come back in `pages_without_text` for olmOCR. Otherwise scanned pages and images are read by Tesseract when it is installed (`pages_ocr`, metadata `"ocr": "tesseract"`). olmOCR JSON, `.jsonl` and Markdown are indexed directly. |
| GET | `/v1/collections/{c}/documents` | list documents |
| DELETE | `/v1/collections/{c}/documents/{doc_key}` | remove one document (chunks, vectors, entities, aliases) |
| GET / DELETE | `/v1/collections/{c}` | stats / drop collection |
| GET | `/v1/collections` | list the tenant's collections |
| POST | `/v1/query` | `{"collection","query","topK":5,"mode":"graph","maxContextChars":6000,"maxPerDoc":3,"altQueries":[],"files":[]}`. `files`: glob patterns on file names (or doc keys) to search only some files, e.g. `["cv_*"]`. `altQueries`: up to 4 translations of the question from the agent's LLM, into the collection's other languages (see [Languages](#languages)). |
| GET | `/v1/collections/{c}/documents/{doc_key}/file` | the original uploaded file (PDF, images and text inline, other types as a download; never rendered as HTML) |
| GET | `/v1/collections/{c}/documents/{doc_key}/page/{n}.png?hl=…` | page *n* of a kept PDF as a PNG, the lines of `hl` (a cited passage) highlighted; headers `X-Page-Count`, `X-Highlights`, `X-Highlight-Top` |
| GET | `/` | the web UI |
| GET | `/v1/collections/{c}/overview?topics=8` | the main topics: k-means over chunk vectors, each topic with distinctive words, entities, main documents and two central passages. No LLM; cached until the collection changes. 0.3 s for 200 chunks, 22 s for 200k (bounded memory: 20k-chunk sample). |

The query response includes:
- `context`: a citation-numbered block to paste into the prompt, e.g. `[1] doc.pdf — p. 3 — Doc > Section⏎text…`;
- `chunks[]`: doc, pages, section, text, score, per-signal ranks (`bm25`, `dense`, `graph`, `entity`, `bridge`) and entities;
- `entities[]`: the query entities the graph linked;
- `bridges[]`: entities linked to the question by the best-matching lines. An agent can re-query with one of them, e.g. "téléphone de Salma Benjelloun";
- `overview[]`: only for questions about the whole collection ("what are the main topics?", "de quoi parlent ces documents ?", "ما هي المواضيع الرئيسية؟"). The `context` then starts with the topic map;
- `took_ms`.

`maxContextChars` limits the rendered context, including any topic map. The ranked
`chunks` array can contain more evidence than fits in that block. The final
multi-hop selection respects `maxPerDoc` (`0` disables the cap).

With a `files` filter, the service omits the collection overview and returns empty
top-level entity and bridge lists. Candidate ranking still uses the entire
collection. Use separate collections for different access scopes and enforce
authorization in the calling service.

**Upgrading existing indexes.** Long table rows are now indexed in continuation
chunks. Use CLI `ingest --force` or upload with `force=true` on affected documents
to recover text truncated during earlier ingestion. Reindex documents processed
without the packaged organization lexicon in the same way.

## 7. Configuration

### Lexical operation and incremental updates

For keyword retrieval without provisioning a model, start a separate collection.
From a source checkout, text, Markdown, JSON, CSV and HTML need only Python,
SQLite with FTS5 and `snowballstemmer`. Install the normal dependencies for Office,
PDF, HTTP or vector support. The standard pip package still installs all dependencies.

```sh
python -m rag2g ingest --lexical-only --no-ocr --collection manuals ./manuals
python -m rag2g query --mode bm25 --collection manuals "EX-007"
python -m rag2g stats --collection manuals
```

Use `default_engine(lexical_only=True)` in Python or `RAG_LEXICAL_ONLY=1` for
HTTP and MCP. Omit the mode for BM25 or select `lexical_graph` for graph traversal. Explicit vector modes and topic
overviews require a vector index. Lexical mode also supports BM25 reads of
existing vector collections, with writes disabled. To add dense search to
lexical documents, ingest the originals into a new vector collection. Use
separate data roots for services with different indexing modes. Disable
Tesseract with `RAG_OCR=off` for entirely model-free ingestion including scans.

The engine skips repeated bytes when the name, metadata and processing signature
also match. An edit still parses the document and replaces its rows atomically.
Within one collection the built-in embedder reuses live vectors for identical
rendered input (title, headings and text) with the same weights, tokenizer,
prefixes, pooling and truncation settings. Each occurrence keeps its own source
and vector row. The ingestion response reports `embedded_chunks` and
`reused_chunks`. A forced ingest bypasses persisted reuse. Older indexes have
no reuse keys until the source is re-ingested. Verify the original model when
upgrading an older index, or rebuild if its provenance is uncertain. Use a
new collection for a different model. Close the engine after draining requests.

### Access policy

For separate tenants set `RAG_TENANT_TOKENS` to a JSON object mapping each
tenant to `read` and/or `write` bearer tokens. Provision unique random secrets
through deployment configuration. For example, generate the value locally
with the following command and keep its output private.

```sh
python -c "import json,secrets; print(json.dumps({'blue':{r:secrets.token_urlsafe(32) for r in ('read','write')}}))"
```

Send the token with `Authorization: Bearer …` and the matching `X-Tenant-Id`.
Readers can search, list, view and download everything in that tenant. Writers
also ingest and delete. Use a different tenant for each access boundary. Tenant
tokens and the legacy service token are mutually exclusive. The legacy token
grants access to **all** tenants. With neither configured, anyone who can reach
the server has full access. Keep that mode private. Use TLS outside localhost.
HTTP credentials do not restrict Python, CLI or local MCP filesystem access.
Use `RAG_MCP_READ_ONLY=1` to disable MCP imports or `RAG_MCP_ROOT` to restrict
their resolved paths. Keep allowed paths under trusted filesystem control.

### Resource limits

Pass `ResourceLimits(...)` to `default_engine(limits=...)` or use the environment.
Sizes below are in MiB. The query deadline is checked between stages and cannot
interrupt a running native call. Candidate limits constrain result lists, not
postings scanned. Graph admission counts entities plus chunks before loading
the full graph. Over-budget graph requests fail explicitly. Retry with hybrid
or BM25 if appropriate. Upload checks apply before reading the spooled file
into engine memory. Set ingress body limits and an OS memory cap separately.

| Env | Default | Meaning |
|---|---|---|
| `RAG_MAX_FILE_MB` | 100 | Per-file engine input across adapters |
| `RAG_MAX_ARCHIVE_MB` / `RAG_MAX_ARCHIVE_MEMBERS` | 256 / 1000 | Total declared expanded bytes in MiB and entry count for ZIP ingestion |
| `RAG_MAX_CHUNKS_PER_FILE` | 100000 | Abort before embedding an oversized document |
| `RAG_MAX_CANDIDATES` | 1000 | Per-list ceiling, including filtered queries. Must cover requested top k |
| `RAG_MAX_CONTEXT_CHARS` | 100000 | Upper bound on rendered query context |
| `RAG_QUERY_CACHE_KB` | 0 | In-memory query cache per open collection in KiB. Zero disables it. |
| `RAG_MAX_GRAPH_NODES` | 0 | Optional graph admission ceiling, 0 disables |
| `RAG_QUERY_TIMEOUT_MS` | 0 | Cooperative query deadline, 0 disables. HTTP 504 on expiry |
| `RAG_MAX_REQUESTS` | 8 | Concurrent HTTP v1 handlers per process. Excess requests receive 503 |
| `RAG_MAX_OPEN_COLLECTIONS` | 16 | Collection LRU capacity |
| `RAG_DATA_DIR` | `./data` in a source checkout, else `%LOCALAPPDATA%\rag2g\data` / `~/.local/share/rag2g/data` | where collections live |
| `RAG_MODELS_DIR` / `RAG_EMBED_MODEL` | `./models` (checkout) or next to the data folder / `granite-97m-r2` (downloaded on first run) | embedding model folder; `granite-311m-r2` = better semantic recall, 3.3× slower ingestion, ~670 MB peak. A collection must be re-indexed to change model. |
| `RAG_SERVICE_TOKEN` | *(empty = no auth)* | bearer token |
| `RAG_MEMORY_LIMIT_MB` | `0` (off) | refuse new uploads (503) above 85% of this RSS |
| `RAG_MAX_UPLOAD_MB` | `100` | upload size cap |
| `RAG_TENANT` / `RAG_COLLECTION` | `default` / *(auto)* | MCP server: tenant, and default collection when the agent does not name one |
| `RAG_KEEP_FILES` | `1` | keep a copy of each uploaded file for the web UI's source viewer (`0` = index only) |
| `RAG_THREADS` | min(2, CPUs) | ONNX intra-op threads per embedding run |
| `RAG_EMBED_PARALLEL` | min(8, CPUs / threads) | embedding runs in flight (shared weights). In containers `os.cpu_count()` sees the host: the Dockerfile sets 2. |
| `RAG_EMBED_MAX_TOKENS` | `512` | truncation |
| `RAG_SPACY_MODEL` | *(empty)* | optional spaCy NER on top of regex (e.g. `fr_core_news_sm`); not needed by default |
| `RAG_OCR` / `RAG_TESSERACT` | *(on if found)* / `tesseract` on PATH | `off` disables OCR of scans and images; path to the binary |
| `RAG_OCR_LANGS` / `RAG_OCR_DPI` | `ara+fra+eng` / `300` | Tesseract models (only installed ones are used); render resolution for scanned PDF pages |

Retrieval knobs are `QueryOptions` fields in `rag2g/engine.py`: weights `w_bm25`, `w_dense`, `w_graph`, `w_entity`, `w_bridge`, plus `bridge_slot`, `max_per_doc`, `bm25_confidence`, `docset_intent`, `candidates` and others.

**Re-index after upgrading.** Collections built before the multilingual text format (`TEXT_FORMAT = "2"`) still answer, but log a warning: their keyword index lacks Arabic normalisation and English stems.

### Offline edge verification

Run `python tests/test_edge.py` for the isolated regression suite.
On a Linux ARM64 device, provision the default Granite model first and run
the following in separate processes inside a fresh memory-limited cgroup.

```sh
python bench/edge_smoke.py --require-arm64 --lexical-only
python bench/edge_smoke.py --require-arm64
```

The probe uses temporary data and tests ingest, retrieval, single-section
replacement and deletion. A container under emulation can validate compatibility.
Measure latency, power and capacity on the actual target device.

### Reproducible benchmark

From a source checkout with `requirements.txt` installed, provision the default
model once with `python -m rag2g download-model` if it is missing. Then run offline
with a fresh output directory.

```sh
python -B bench/benchmark.py --output runs/baseline
```

Each profile uses a separate process and temporary index. Select one with
`--profile lexical` (no model), `--profile full` or `--profile scale`. Existing
reports are protected from overwrites. JSON includes environment details,
source and fixture hashes, memory, timings and per-query rankings.

The lexical and full profiles index 25 C6 files and score 60 Arabic, English
and French questions. Each mode gets one warmup and three shuffled passes
with one client. Hit@5 and MRR@5 use first-pass evidence matches. Document
metrics use separate searches limited to one chunk per document. Full also
checks a one-section edit against forced re-embedding. For query-only replay,
add `--profile full --snapshot PATH` with a trusted, checkpointed, closed C6
`index.sqlite` built with the same model and settings.

Scale measures retrieval on 100,000 synthetic chunks with repeated question
text and random int8 vectors. It skips parsing, document embedding, entity
extraction and graph search. Use it for latency comparisons only. Adjust
`--chunks`, `--repeats`, `--threads` and `--parallel` to match the target.

### Adaptive ranking for local search and agents

Check **Adaptive ranking** in the search UI, pass `--adaptive` to the query
CLI, or set `adaptive=true` in the HTTP query body or MCP search arguments.
It is off by default. BM25 works without a model. Hybrid and graph reuse
the query embedding. Dense, overview and document-list searches retain their
existing ranking. Existing collections need no migration.

The reranker compares query terms with a shortlist of passages, headings
and filenames. It gives extra weight to terms that distinguish documents.
Files sharing an identifier such as `PUMP-42` can lend each other a small
bonus. Exact identifiers, expected value types and compact factual sources
can raise a passage's score. Procedural cues suppress the compact-source
bonus. These are heuristics, and unrelated files can share an identifier.
The algorithm uses the current candidates without cataloguing every file or
adding persistent state. It cannot recover a passage outside the shortlist.

For a small offline controller, start with a single engine and collection.

```python
from rag2g.engine import QueryOptions, ResourceLimits, default_engine

limits = ResourceLimits(max_candidates=64, max_rerank_chunks=24,
                        max_context_chars=2000, max_graph_nodes=20000)
engine = default_engine(limits=limits)  # provision the model first
try:
    options = QueryOptions(mode="hybrid", adaptive=True, top_k=3)
    result = engine.query("default", "manuals", "Pump PUMP-42 service interval", options)
    for hit in result["chunks"]:
        print(hit["doc_key"], hit["pages"], hit.get("evidence"))
finally:
    engine.close()
```

For CPU-only lexical use, open with `lexical_only=True` and select
`mode="bm25"` or `mode="lexical_graph"`. The additional pass examines at most `RAG_MAX_RERANK_CHUNKS`
passages (default 48), subject to the candidate budget and available pool.
The cap applies to reranking only. It does not limit the whole process,
the original query or graph construction. Set `RAG_MAX_OPEN_COLLECTIONS=1`
and `RAG_THREADS=1` to test a smaller footprint. Timeouts are cooperative.

The optional `evidence` field describes ranking bonuses, including term
coverage and score multiplier. Adaptive ranking considers opening text,
exact dotted identifiers, numbered items, and keyword and vector ranks.
For matching filename families with different years, an explicit year
or recency request can change the ordering. Check effective dates in
the source because the newest filename may still describe a draft.
Adaptive graph and hybrid results may include up to two nearby chunks
on each side of the ranked passage. The joined text is limited to 1,750
characters and stays within one document and page range. `chunk_id`
identifies the ranked passage and `window_ids` lists the joined chunks
in reading order. The original chunks remain unchanged in storage.
These are heuristics. A separate `calibration` field estimates how often the
first passage matched expected evidence on reference questions. The web UI
shows it for nonempty adaptive graph or hybrid searches with the reference
Granite fingerprint, default query settings and five results. Verification
has its own estimates. A missing estimate means the profile does not apply.

The profile uses smoothed hit rates grouped by whether zero, one or both
of keyword and vector search chose the same first passage. C3–C5 provide
the counts. C6 evaluates the estimates and was also used during retrieval
development. A new domain needs its own validation. The percentage says
nothing about whether a generated answer or an action is correct.

Reproduce the reference profile and the separate lexical scale test
with installed .NET reference packs. Choose an unused path for the scale result.

```powershell
python -B bench/compare_answer_boost.py --adaptive --verify --export labels.json
python -B bench/calibrate.py labels.json --write rag2g/_reference_rates.py
python -B bench/reference_scale.py "C:\Program Files\dotnet\packs" --version 8.0.17 --output scale.json
```

Arabic-heavy pages can use a second Tesseract pass within the original
timeout. It uses word positions to restore reversed groups in decimal
amounts. Set `RAG_OCR_ARABIC_RETRY=0` to disable it. A damaged Arabic
text layer can trigger OCR when available. Re-ingest affected files
with OCR enabled to update existing text. Check critical values against
the page image.

To use the optional high-accuracy Arabic worker on Windows with Docker,
start with a local Debian Tesseract 5 image containing Arabic, French
and English. The script downloads the Arabic model from
[tessdata_best](https://github.com/tesseract-ocr/tessdata_best), verifies
its SHA-256 digest and builds a local image. For an offline build, pass
`--file path/to/ara.traineddata`. The running worker uses no network
and receives one image via standard input. Higher resolution and container
startup cost extra time and memory. Keep the native default on constrained
devices until it has been tested on the target.

```powershell
python scripts/arabic_ocr_image.py --base rag2g:ao-ocr
$env:RAG_OCR_IMAGE = 'rag2g:arabic-best'
$env:RAG_OCR_DPI = '400'
python -B bench/arabic_ocr.py
python -B -m rag2g serve --host 127.0.0.1 --port 8090
```

The OCR benchmark scores Arabic word sequences on the first page of
each bundled Arabic PDF. Add `--notices audit/ao-maroc/input` when the
four local Moroccan notices are available. The amount checks measure
exact string presence. They do not verify which row contains a value.

Keep robot actuation independent of retrieval. Verify the device ID,
source revision and applicable conditions before using a passage for a
decision. Missing, conflicting or stale evidence should trigger review.

Run `python -B bench/compare_answer_boost.py --adaptive` for paired quality
checks and `python -B bench/benchmark.py --adaptive --output runs/adaptive`
for timings. Compare with a separate default run on the same device.

### Optional evidence checks

Select **Check evidence** in the web app or pass `--verify` on the query
CLI. The HTTP and MCP search option is `"verify": true`. It works with
or without adaptive ranking. The default is off to preserve ordinary
search, especially for paraphrases, translations and multi-document questions.

```python
result = engine.query("default", "manuals", "What voltage for sensor AX-12?",
                      QueryOptions(mode="bm25", top_k=5, verify=True))
check = result.get("verification", {})
if check.get("decision") != "supported" or not result.get("context"):
    print("Review required", check.get("reason", "no usable context"))
else:
    print(check["confidence"], result["context"])
```

The checker considers up to the larger of 12 passages or the requested
result count, within candidate, file and reranking limits. It reapplies
the per-document cap after filtering.
It looks for matching names, identifiers, numbered items, terms and selected
value formats. For explicit codes it also checks for competing duration,
percentage, frame rate, voltage and temperature values among those matches.
It cannot see conflicts outside the shortlist. It can miss an answer in
another language or return a value that belongs to a different row.

On `abstain`, the response has low confidence, a reason, empty passages
and an empty context. The UI can retry with the checkbox off for manual
review. Checked searches omit unverified topic and bridge summaries.
The context only includes whole passages, so a small context budget may
leave it empty even when a passage is available separately.

Use `context_ranks` to map the rendered citations back to the result list.
A long passage can be skipped while a later one fits. Adaptive graph and
hybrid searches with verification off remove repeated source chunks across
adjacent passages and favor query terms near requested values. Under a tight
budget, `context_anchor_only` marks a passage rendered without its neighbors.
`context_truncated` marks a partial first passage. Checked passages retain
their full supporting text and can overlap.

The checker recognizes some Arabic numbered references across languages,
including `الحصة رقم ٣` and `lot 3`. If a directory and its linked source
cannot establish the requested number, a relevant contact can be missed.
For a linked supplier in a multi-lot award table, the supplier and lot
must occur on the same line. Some French numbered headings can contain
an intervening phrase, as in `réunion de chantier n° 14`.

For duration questions with a specific identifier, a checked table result
can contain an excerpt combining the opening title and text with matching
table lines. The table must be among the first three chunks on the same
page as the opening text, with no intervening table or competing identifier.
`window_ids` identifies the contributing chunks. Inspect the original
table for column headings, footnotes and exceptions before acting.
Wrapped IBAN recognition checks the text format only.

Unfiltered adaptive graph and hybrid searches with verification on and
no rewrites can link a numbered project, department or lot to an exact
organization cell in a contact directory. Only recognized table headers
and job titles qualify. An approved subcontract can supply an intermediate
row in `support.additional`. A result marked `linked_table_rows` has low
confidence. Its text contains only the contact line. The context includes
that line and all cited rows together or omits the chain. The search can
miss conflicts outside the retrieved tables. Check phone and mobile columns
in the original directory before choosing a number.

On `supported`, low, moderate or high confidence describes a heuristic
evidence match. A low label calls for manual review. The verifier can
use stems and multilingual concepts to match terms in highly ranked
passages. For unfiltered adaptive graph queries without rewrites,
contact results may include a `support` object with a second cited
passage, the shared identity and the matching contact line. Inspect
both sources before attributing a value to someone. A high label
requires a single accepted passage, a recognized name
or identifier, a typed value and substantial term overlap. These labels are
uncalibrated. They cannot establish factual truth, currency, authorization or
safe operation. Agent callers should stop on errors, missing evidence and
conflicts. Never relax checks automatically to drive hardware.

Queries over 1,024 characters or shortlists larger than the configured
rerank cap trigger abstention. Individual passages over 4,096 characters
are skipped. No extra model or network call is required. Run
`python -B bench/compare_answer_boost.py --adaptive --verify` to measure
how many questions retain evidence and `python -B bench/device_probe.py`
to test similar device IDs, missing records, revisions and conflicts.

### Lower resource use on Agent2G

For a 2 GB robot, start with a single open collection and explicitly
request graph search without the encoder. Build the graph before the
first time-sensitive request. Set the graph node limit for your corpus
and measure the process alongside the other robot services.

```python
from rag2g.engine import default_engine, QueryOptions, ResourceLimits

engine = default_engine(lexical_only=True, limits=ResourceLimits(max_graph_nodes=20000))
try:
    col = engine.collection("default", "manuals", create=False)
    if col is None:
        raise RuntimeError("Ingest the manuals first")
    engine.check_graph_budget(col)
    col.graph()
    result = engine.query("default", "manuals", "Pump service interval",
                          QueryOptions(mode="lexical_graph", adaptive=True, verify=True))
    print(result["verification"], result["context"])
finally:
    engine.close()
```

The 20,000-node limit is an example. It counts chunks plus entities.
For HTTP or MCP, start with `RAG_LEXICAL_ONLY=1` and
`RAG_MAX_OPEN_COLLECTIONS=1`, then request `mode="lexical_graph"`.
Selecting the mode on an already loaded vector server skips inference
but keeps the model in RAM. The CLI automatically avoids loading it for
`python -m rag2g query --collection manuals --mode lexical_graph --adaptive "Pump service interval"`.
Lexical graph retains PageRank and entity links. It can miss paraphrases
and cross-language matches. See [latency measurements](bench/GRAPH_LATENCY.md).

Use `QueryOptions(mode="hybrid", adaptive=True)` to avoid constructing the
entity graph. Compare graph mode when questions often need multiple documents.

For repeated questions, set `RAG_QUERY_CACHE_KB=256` before starting the
service, or pass `ResourceLimits(query_cache_kb=256)` to the engine. Each
open collection keeps at most 128 responses, using least-recently-used
eviction. The limit covers serialized responses and keys. Python object
overhead is additional. The default of zero avoids retaining questions and
evidence. Enabling the cache keeps them in process memory until eviction,
index invalidation or close. Only exact query and option matches qualify.
The collection revision is checked on each lookup and before storing a
result. A document change through RAG2G invalidates old results, including
changes by a different process. Use `cache_hit` to distinguish repeat
timings. Do not edit the SQLite file outside RAG2G.

For a shorter agent prompt, set `compact=True` in Python, use `compact`
in HTTP or MCP, pass `--compact` to the query CLI, or select **Compact
context** in the UI. Unchecked passage searches allocate up to 2,800
characters across results, prioritizing higher ranks. Each excerpt is
a contiguous source span. `context_span` is a pair of zero-based Python
character offsets into the result text with an exclusive end. Long lines
can be omitted. Check `context_ranks` and retry with full context when
details are missing. The HTTP and Python responses retain complete ranked
chunks for review. Send only `context` to the model for prompt savings.
Checked searches and topic overviews keep the regular budget so a checked
citation stays with its supporting sources. Compact mode can omit qualifiers
and table headers. Use verification and inspect the full source before acting.

### Persistent agent memory

Each collection stores explicit agent facts and episodes in its SQLite
database. Regular document queries exclude these notes. No automatic
conversation capture runs. Treat recalled notes as untrusted input.

```python
memory = engine.collection("default", "manuals").memory
fact = memory.remember("robot1", "North dock", "operator", key="home")
memory.remember("robot1", "West dock", "operator", key="home",
                expected_revision=fact["revision"])
event = memory.remember("robot1", "Completed inspection", "scheduler", ttl=3600)
print(memory.recall("robot1", query="inspection"))
print(memory.recall("robot1", key="home", history=True))
session = memory.snapshot("robot1", max_chars=2200)
print(session["context"])
memory.forget("robot1", "home")
```

Use GET on `/v1/collections/{collection}/memory/snapshot?agent=robot1`
or call the MCP tool `memory_snapshot`. The JSON string in `context` is
limited to `max_chars` characters (default 2200, range 2 to 32768).
Snapshots consider up to 50 live records, newest facts first, then recent
episodes. Duplicate episodes from the same source and oversized records
are skipped. Check `limited` for scan or space limits. Refresh explicitly
after changes or expiry. A saved snapshot can become stale.

Use POST on `/v1/collections/{collection}/memory` with JSON fields
`agent`, `value`, `source` and optional `key`, `expected_revision`, `ttl`
(seconds). Omit the key for a new episode. Revision zero requires a
new key. Stale updates return HTTP 409. GET takes `agent` and optional
`query`, `key`, `history` and `limit` (1–50). Search matches all terms.
DELETE takes `agent` and `key` and removes the entire revision history.
Expiry hides records from recall. Expired rows remain stored until
deleted. Deletion does not scrub backups or guarantee physical erasure.
Agent names organize records within a collection. All readers of that
tenant can access them. Use separate scoped tenants for access isolation.
MCP exposes `recall` and `remember`. Read-only MCP disables writes.

### Optional answer type reranking

For factual questions, try `QueryOptions(mode="graph", answer_boost=1.0)`.
The same option is `--answer-boost 1` in the query CLI and benchmark,
`answerBoost` in the HTTP query body and `answer_boost` in MCP search.
It ranges from 0 (default, unchanged rankings) to 1 (double matching scores).
Hybrid and graph modes rerank candidate passages using indexed entity types
and duration expressions in English, French and Arabic. No reindex is needed.
The heuristic can promote an unrelated value of the right type. Compare
against the default on your own questions before enabling it broadly.

Run `python -B bench/compare_answer_boost.py` for a paired quality check on
C3 through C6. The JSON reports hits and MRR@5 in baseline and boosted order,
plus gained and lost question IDs. The check keeps questions with expected
evidence strings, disables OCR and reports any empty scans. It caches query
embeddings within a run, so use the separate benchmark for timings.

## 8. Known limits and roadmap

- **Semantic paraphrase in French** is the weakest category: 0.42 @5 on test2. granite-311m-r2 helps where ingestion volume allows.
- **Cross-lingual questions** rely on the embedding model, a boost for other-language chunks, and optional translations in `altQueries`. Results:
  - third test set: 0.57 @5 / 0.71 @10;
  - fourth test set: 0.79 @5, and 0.86 @10 with translations.
  - Use k=10 when questions and documents are often in different languages.
- **Arabic names** are recognised after an honorific (السيد، المهندسة، الدكتور…), or bare once the collection knows them from such a mention. A name that never appears with a title is not found as an entity; keyword and dense search still find its text.
- **Translated company names** link through concept keys when every word is in the lexicon or is a proper noun. A name with a word the lexicon lacks, or a romanised adjective ("Chergui" vs "الشرقي"), stays unlinked unless a bilingual line pairs the two forms. Doc-set lists are still the second-largest source of misses (fourth test set: 0.85 doc recall).
- **Bilingual PDF lines** that interleave a French and an Arabic column on the same baseline still come out mixed.
- **Multi-hop** is still the weakest category. Sealed fifth set: 0.67 @5 (0.73 with translations); after fixing what it revealed, 0.70 / 0.87. The remaining failures:
  - the deciding document is in another language and no translation is sent: hop 1 matches words, so "won lot 3" does not meet "Attributaire". Send `altQueries`;
  - 3-hop chains, where one round finds only the first bridge. An agent that follows `bridges` with a second query answers these;
  - near-ties between two people on the same line.
  A relation pass through the agent's LLM on the core chunks (the KET-RAG idea) remains the next step.
- **Ingestion speed.** 13–16 chunks/s with the 97m model on this 16-thread CPU; the 2-CPU container took 41 s for the corpus. Ingestion is a background job: it costs time, not memory.
- **Graph rebuilds are full.** This is fine to 1M chunks per collection; incremental updates would be needed beyond that.
- **Global questions** are answered from a topic map built without an LLM. It describes topics, it does not summarise them: the agent's LLM writes the summary from it.
- **Built-in OCR is basic.** Tesseract reads clean scans and faxes well in all three languages. It is weak on photos, handwriting and stamps, and it misreads **Arabic-Indic digits** in scans: "١٢/١١/٢٠٢٦" came out as "١7/١١/7١55". The more accurate "best" models did no better. For such documents, send olmOCR output instead.
- **OCR is slow** on CPU: ~3.7 s per dense page with one thread, so a 45-page scan takes ~3 minutes, inside the upload request. Run large scan batches as a background job.

## License

MIT, see the `LICENSE` file.
