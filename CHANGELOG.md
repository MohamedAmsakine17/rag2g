# Release history

## 0.6.0

- Added bounded comparison searches, numerical revision and date matching, Arabic-to-French query expansion, and adaptive reranking for measurements and time periods.
- Carry spreadsheet labels and fiscal headers across passages. Reindex tables to use the new layout.
- Included a 68-question [professional retrieval benchmark](bench/compare/professional/update/README.md) with separate ranking and reindexing results.

- Added `lexical_graph` for keyword and entity graph search without an encoder. Reduced repeated link scans, spelling checks, query CPU usage and word-cache limits. Bundled precomputed organization lookups.

- Reduced repeated Unicode and entity processing. Added optional per-collection query caching and compact extractive contexts for smaller prompts.
- Adaptive graph and hybrid searches reduce overlap and prefer passages with relevant nearby values. Query responses list the citations included in the context.
- Added bounded memory snapshots for Python, HTTP and MCP clients.
- Tightened Arabic numbered references, contact row matching and mixed-device checks. Refreshed reference rates.
- Added document-scoped duration table excerpts, wrapped IBAN recognition and percentage question handling. Linked contacts in multi-lot tables require a matching row.
- Added linked contact rows for numbered assignments with citations for intermediate subcontract records.
- On the same 234 development questions as 0.5.0, adaptive graph first hits rose from 134 to 138 and top-five hits from 201 to 202. With verification enabled, top-five hits rose from 142 to 148. Some old hits included unrelated supporting citations. The separate 69 multilingual questions retained 54 top-five hits without verification.

## 0.5.0

- Added adaptive ranking, bounded same-page context, linked citations and optional evidence checks for multilingual retrieval.
- Added reference hit-rate estimates for compatible Granite searches and calibration tools.
- Added SQLite agent memory with revision checks, expiry, search and deletion.
- Improved Arabic OCR, including damaged text detection and decimal group ordering. An optional Docker worker supports higher-resolution OCR.
- Added lexical-only operation, resource limits, scoped tenant credentials, read-only MCP controls and edge-device tests.

### Upgrading

Back up your data directory with the service stopped before upgrading. Opening a writable collection adds memory tables. Existing files retain their indexed text until re-ingested. Re-ingest affected scans to use the OCR changes. Adaptive ranking and verification remain opt-in. Agent memory is shared within tenant permissions.

### Evaluation

On 234 development questions, adaptive graph searches returned matching evidence in the first result for 134 questions and in the first five for 201. The ranked passage alone accounted for 119 first hits. The other 15 used nearby text. With verification enabled, 142 questions retained matching evidence, 53 returned passages without a reference match and 39 received no passages.

On a separate 69-question multilingual set, the first five included matching evidence for 54 questions. The first document matched for 33. Results depend on the collection and language mix. These measurements do not establish factual correctness or suitability for autonomous hardware decisions.
