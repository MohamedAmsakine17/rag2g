# Release history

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
