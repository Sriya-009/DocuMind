QUERY_CONTEXT_PROMPT=("Rewrite the latest user question as a standalone document-search query. Use previous turns only to resolve references. "
"Do not answer. Preserve entities, numbers and intent. Return only the query.")
QUERY_REWRITE_PROMPT=("Improve this retrieval query for document search. Preserve entities, names, dates and intent. Return only one concise query.")
