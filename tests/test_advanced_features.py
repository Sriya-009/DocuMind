import pytest
from src.evaluation.evaluator import retrieval_recall_at_k,citation_coverage
from src.generation.rag_chain import validate_citations
from src.database.document_store import DocumentStore

def test_recall_at_k():
    assert retrieval_recall_at_k(["a","b"],["b","c"],2)==0.5

def test_citation_coverage():
    sources=[{"source":"handbook.pdf","page":2}]
    assert citation_coverage("Attendance is required [Source: handbook.pdf, page 2].",sources)==1.0

def test_invalid_citation_removed():
    answer="Policy applies [Source: fake.pdf, page 99]."
    assert validate_citations(answer,[{"source":"handbook.pdf","page":2}])=="Policy applies."

def test_sqlite_foreign_keys_and_cascade(tmp_path):
    db=DocumentStore(tmp_path/"test.sqlite")
    db.ensure_conversation("c1")
    db.add_message("c1","user","hello")
    db.delete_conversation("c1")
    assert db.get_messages("c1")==[]
    with db.connect() as con:
        assert con.execute("PRAGMA foreign_keys").fetchone()[0]==1
