# DocuMind AI V3.4.2 — Reliability and Frontend Hardening

A local-first document intelligence workspace built on the existing V2 architecture: **Streamlit + LangGraph + Gemini + Hugging Face embeddings + ChromaDB + SQLite**.

## V3.4 implementation
- Transactional SQLite ingestion locks prevent duplicate concurrent jobs; long-running jobs renew their leases in a heartbeat thread.
- New uploads are durably written before lock acquisition, so interrupted first-time uploads retain a retryable source path. Expired jobs are recovered with atomic status transitions, and orphaned `.staging` / `.uploading` files are cleaned only when not referenced by SQLite.
- Re-indexing preserves the previous active source and index on failure; activation remains guarded by the current lock token.
- Versioned staging writes to ChromaDB and SQLite FTS5. The active `index_version` is switched only after staged vectors and keyword chunks are inserted and verified. Old versions are cleanup candidates only after the active pointer changes.
- Failed/interrupted uploads preserve the original file, record the failure reason and can be retried from the library.
- Genuine independent semantic and keyword retrieval, weighted Reciprocal Rank Fusion and optional local cross-encoder reranking.
- LangGraph workflow nodes for query understanding, follow-up contextualization, independent parallel semantic/keyword retrieval, RRF fusion, reranking, relevance grading, bounded query rewrite, context building, Gemini generation, separate claim extraction, claim verification and deterministic citation validation.
- Claim IDs and structured citations are returned internally. Validation checks that answer citations are associated with the evidence assigned to the corresponding verified claim, in addition to checking source/page membership and uncited factual sentences; Gemini's claim grader is an additional model-based check, not proof.
- Exact answer retry limits are enforced (zero means no regeneration; one means at most one regeneration). Retrieval continues with the surviving branch if semantic or keyword retrieval alone fails; both-branch failures return a clear error.
- Optional CrossEncoder failures are logged and surfaced as reranker diagnostics while RRF-ranked results remain available.
- FTS5 supports quoted phrase queries, token queries and active-version/document filtering. Hybrid fusion deduplicates by stable chunk identity and uses a configurable candidate pool.
- Persistent conversations, selected-document restoration, summary memory, message-count and token-budget context trimming, rename/delete, and JSON/Markdown/PDF export.
- Hierarchical summaries, executive/key-point/date/definition/table summaries, page/section summaries and cited multi-document comparison.
- Single-document, multi-document and entire-library Q&A modes.
- PDF, DOCX, TXT, CSV, XLSX and PPTX loaders; nested DOCX tables and heading hierarchy, CSV encoding/delimiter detection, XLSX formula/cache/number-format metadata, PPTX chart data and speaker notes, and optional mixed-page OCR with confidence reporting, timeouts, retry and memory/pixel bounds.
- Retrieval metrics: Precision@K, Recall@K, MRR, NDCG, context precision/recall, citation coverage and unsupported-claim rate.
- Local health checks, structured application logging, FTS5 integrity checks, coordinated cross-process storage locks, hashed backup manifests, staged rollback-capable restore, interrupted-restore recovery and post-restore Chroma/FTS reconciliation.
- Frontend improvements include document sorting, PDF page navigation, source-passage highlighting, OCR confidence indicators, comparison export, and reranker/retrieval diagnostics in analytics.
- LangGraph now routes summary and comparison intents through dedicated document-intelligence workflows, verifies their claims/citations, applies node-level timeouts, and reports node timing traces.
- Hybrid retrieval uses configurable weighted RRF, calibrated CrossEncoder sigmoid scores, cross-document duplicate-passage suppression, exact numeric/date query expansion, and before/after reranking evaluation.
- Claim verification includes deterministic numeric/date checks and model-assisted contradiction reporting; semantic answer evaluation is exposed separately from lexical-overlap proxies.

## Windows setup
```powershell
py -3.14 --version
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```
Add your Gemini key to `.env`, then:
```powershell
python check_setup.py
python -m pytest -v
streamlit run app.py
```

## OCR
OCR is optional. Set `OCR_ENABLED=true` in `.env`, install Tesseract OCR separately and ensure `tesseract.exe` is on PATH. PyMuPDF renders pages and pytesseract invokes the Tesseract executable. Mixed text/image PDFs retain their original page numbers. OCR errors are recorded against the document job.

## Retrieval details
Semantic candidates come from ChromaDB. Keyword candidates come independently from SQLite FTS5/BM25 (with a token-overlap fallback if FTS5 is unavailable). Weighted RRF fuses ranks without comparing incompatible raw score scales. The optional CrossEncoder reranker scores the fused candidate pool. Its model weights may download on first use; set `RERANKER_ENABLED=false` for a no-download fallback.

## Re-indexing and V2 migration
V3 retains the V2 database and Chroma directory. On startup, the app backfills SQLite keyword chunks for already-indexed V2 documents whose text chunks are not yet in SQLite. It does not need to delete the old vector database. The active version pointer prevents staged or superseded versions from appearing in normal retrieval.

## V3.4.2 reliability and frontend hardening
- Chroma persistence errors now abort backups with a full exception log; copied snapshots are SQLite-integrity checked and reopened through ChromaDB before use.
- Full backup replacement is staged. The previous valid backup is preserved until the replacement has passed validation; failed attempts write a separate failure manifest with the reason.
- LangGraph node work now has bounded running-plus-queued admission. Timed-out running tasks retain capacity until they actually exit, preventing unlimited queued work. Configure `GRAPH_MAX_WORKERS` and `GRAPH_MAX_PENDING` in `.env`.
- Graph errors distinguish timeout, quota, rate limit, authentication, model, embedding and storage categories.
- The document library adds file-type and processing-status filters, upload-size checks, file-size/date metadata and an explicit delete confirmation.

## Latest verification status
- Python syntax compilation passed on CPython 3.13.5.
- Focused regression selection: **76 passed**.
- Full pytest collection is blocked by missing `langchain_core`, `langchain_huggingface`, `langgraph` and `langchain_text_splitters` packages.
- CPython 3.14.6 is not installed in the build environment. No Python 3.14.6 lock file was generated here.
- Real ChromaDB persistence, complete application backup/restore, live Gemini and Windows filesystem behavior still require validation on the target machine.
- Frontend syntax and static regression checks passed; browser-level Streamlit interaction and responsive testing remain outstanding.

## Security and deployment boundaries
- Upload extension, PDF signature, byte-size and page-count checks are applied.
- Extracted document text is explicitly treated as untrusted evidence, never as system instructions.
- API keys stay in `.env`; logs do not intentionally include document text.
- This is a **single-user local/portfolio application**, not a hardened multi-tenant service. Before public or multi-user deployment, add authentication, authorization, tenant isolation, rate limiting, malware scanning, secret management, encrypted backups, monitoring and a formal privacy/data-retention policy.
- The model-based claim verifier can make mistakes. Inspect citations and source passages for high-stakes use.
- DOCX/CSV/XLSX/PPTX page references are logical paragraph/sheet/slide indexes, not PDF page numbers.
- OCR requires a separately installed Tesseract binary.
- The current graph path returns a completed answer after verification rather than streaming an unverified draft. Conversation history is persisted in SQLite; a LangGraph checkpoint saver is not configured because the workflow is invoked synchronously per user turn.

## Python compatibility
The project targets CPython **3.14.6 exactly**. Package wheel support varies by operating system and release. Validate on the target Windows machine with the install, test and live smoke-test sequence above. A passing syntax compile on a different Python version does not prove runtime compatibility. After a successful install, lock the exact environment using `pip freeze > requirements-lock-py3146.txt`.


## V3.2 reliability additions
- A re-index now stores the incoming source in `pending_upload_path` while leaving the active source path and active index version intact. Existing active chunks remain searchable during re-indexing.
- Startup recovery restores interrupted re-index jobs to the previous indexed status and leaves the pending upload available for retry.
- Transient SQLite BUSY/LOCKED errors receive bounded lease-renewal retries.
- Deletion uses a durable `deleting` tombstone. If cleanup fails or the process exits, startup recovery retries ChromaDB, SQLite and source-file cleanup.
- Claim-level validation checks each factual sentence against the page citations mapped to its verified claim.
- The app creates a daily coordinated SQLite + Chroma snapshot + referenced source uploads under `data/backups/` and writes rotating logs under `data/logs/`.

See `V3.2_RELEASE_NOTES.md` for validation status and deployment caveats.


## V3.4 additions
- Corrected project metadata and visible application version to 3.4.2.
- PyMuPDF is opened once per PDF OCR operation. Sparse and mixed text/image pages are OCR'd and OCR text is merged with embedded text.
- Streamlit startup recovery, FTS optimization, and storage reconciliation run once per process rather than on every widget rerun.
- Daily backups now include a SQLite backup, a coordinated in-process ChromaDB directory snapshot, and a manifest. The UI can download a full application backup.
- Office uploads receive ZIP signature, package structure, entry-count, uncompressed-size, compression-ratio and path checks.
- XLSX extraction retains formula expressions alongside cached values; PPTX extraction includes chart titles and series where available.
- Evaluation includes non-PDF source-location citation coverage, claim citation accuracy, threshold calibration from labelled examples, and before/after retrieval comparison.
- Keyword retrieval expands exact identifiers and quoted phrases while retaining the existing FTS5/BM25 + RRF pipeline.
- Gemini timeout and retry settings are configurable. Optional SQLite-backed LangGraph checkpointing is enabled when the checkpoint package is installed.
- Repeated identical answer regeneration after failed verification is rejected with a safe response.

## V3.4 validation status
- Syntax compilation passed using Python 3.13.5; this is not proof of Python 3.14.6 runtime compatibility.
- 19 selected tests passed across V3.4 upgrade, V3 database, routing, hybrid retrieval and citation suites.
- Full test collection was blocked by missing `langgraph`, `langchain_core` and `langchain_text_splitters`.
- Live Gemini/Chroma workflow and the complete suite must be validated on the target CPython 3.14.6 machine.
- Chroma snapshots coordinate writes within this Python process. For multi-process deployments, stop all writers before taking or restoring a full application backup.
- Full application restore requires stopping the application and restoring the SQLite database, Chroma directory and referenced upload files from the same backup set.


## V3.4.2 follow-up fixes

See `V3.4.2_FOLLOWUP_FIXES.md` for the latest UI sorting/version corrections, component diagnostics, timeout containment behavior, and explicitly unverified release tests.
