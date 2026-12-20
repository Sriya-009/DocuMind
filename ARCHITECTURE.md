# DocuMind AI V3 architecture

## Ingestion and version activation
Streamlit → format/signature/size validation → format-specific loader → page-preserving text → overlapping chunks → local embeddings → staged Chroma vectors and staged SQLite FTS chunks → count verification → original-file swap → SQLite `index_version` pointer commit → best-effort old-version cleanup.

A SQLite `BEGIN IMMEDIATE` processing lease serializes concurrent ingestion of the same content hash/document. Incoming bytes are stored separately as `pending_upload_path`; `stored_path` continues to identify the active source. During re-indexing, the previous active version remains searchable. If the process stops, recovery restores the prior indexed state and leaves the pending source available for retry. A durable `deleting` tombstone lets startup recovery finish interrupted vector/SQLite/file deletion.

## Hybrid retrieval
1. Semantic pipeline: Hugging Face embedding query → Chroma candidate pool.
2. Keyword pipeline: independent SQLite FTS5/BM25 candidate pool; token-overlap fallback if FTS5 is unavailable.
3. Weighted reciprocal-rank fusion; raw semantic and BM25 scores are not compared directly.
4. Optional local cross-encoder reranking.
5. Active-version and document-scope filtering.
6. Relevance grading and bounded rewrite retry.

## LangGraph workflow
Query understanding → follow-up contextualization → parallel semantic and keyword retrievers → weighted RRF fusion → cross-encoder reranker → relevance grading → bounded query rewrite if needed → context builder → Gemini answer generation → separate claim extraction and claim verification nodes → deterministic citation validation node → final answer or insufficient-evidence response.

Retrieval retries and answer regeneration retries are separate bounded counters. Conversation history clarifies references but is never treated as factual evidence.

## Conversation and document intelligence
SQLite stores conversation titles, selected document IDs, summaries, messages and source references. History is trimmed for model context; old messages remain persisted. Summaries are context only. Summarization is hierarchical for large files; comparison preserves document/page references.

## Observability and backup
Local health checks verify dependency imports and writable paths. Structured logs report failures without intentionally dumping extracted content. SQLite online backup uses the SQLite backup API.

## Known limitations
The model-based verifier is not a formal proof. OCR depends on external Tesseract installation. Cross-encoder weights may download at runtime. This is not a multi-user security boundary or hardened public deployment.
