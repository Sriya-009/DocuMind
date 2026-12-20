from types import SimpleNamespace

from src.generation.citation_validator import validate_citations, validate_claim_level_citations
from src.database.document_store import DocumentStore


def test_non_pdf_citation_uses_source_location_not_synthetic_page():
    docs=[{"source":"budget.xlsx","page":3,"source_location":"Sheet Finance, rows 2-18"}]
    answer="Revenue increased in the reported period. [Source: budget.xlsx, location: Sheet Finance, rows 2-18]"
    assert validate_citations(answer,docs)["valid"] is True
    wrong="Revenue increased in the reported period. [Source: budget.xlsx, page 3]"
    assert validate_citations(wrong,docs)["valid"] is False


def test_explicit_claim_mapping_supports_location_citation():
    docs=[{"source":"budget.xlsx","page":3,"source_location":"Sheet Finance, rows 2-18"}]
    claim=[{"claim_id":"claim_1","claim":"Revenue increased.","supported":True,
            "citations":[{"document":"budget.xlsx","location":"Sheet Finance, rows 2-18"}]}]
    answer="Revenue increased in the reported period. [Source: budget.xlsx, location: Sheet Finance, rows 2-18]"
    result=validate_claim_level_citations(answer,docs,claim,[{"sentence":"Revenue increased in the reported period. [Source: budget.xlsx, location: Sheet Finance, rows 2-18]","claim_ids":["claim_1"]}])
    assert result["valid"] is True


def test_cleanup_jobs_table_exists_after_migration(tmp_path):
    db=DocumentStore(tmp_path/"migration.sqlite")
    db.enqueue_cleanup("doc","source_file",{"path":"old.txt"})
    assert len(db.list_cleanup_jobs())==1

def test_document_chunk_source_location_columns_are_migrated(tmp_path):
    db=DocumentStore(tmp_path/"metadata.sqlite")
    with db.connect() as con:
        columns={row["name"] for row in con.execute("PRAGMA table_info(document_chunks)")}
    assert {"source_location","sheet","row_start","row_end"}.issubset(columns)


def test_fts_keyword_search_preserves_sheet_and_row_location(tmp_path):
    db=DocumentStore(tmp_path/"fts-location.sqlite")
    doc_id="f"*32
    db.acquire_ingestion_lock(doc_id,"budget.xlsx","budget-hash","/tmp/budget.xlsx","token")
    db.activate_document({"document_id":doc_id,"filename":"budget.xlsx","sha256":"budget-hash",
        "stored_path":"/tmp/budget.xlsx","page_count":1,"chunk_count":1,"index_version":"v1"},"token")
    db.replace_chunks(doc_id,"budget.xlsx","v1",[{"chunk_id":"chunk-1","page":1,
        "content":"Revenue 2025 increased","source_location":"Sheet Finance, rows 2-4",
        "sheet":"Finance","row_start":2,"row_end":4}])
    found=db.keyword_search("Revenue 2025",limit=5)
    assert found[0]["source_location"]=="Sheet Finance, rows 2-4"
    assert found[0]["row_start"]==2 and found[0]["row_end"]==4
