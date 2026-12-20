from types import SimpleNamespace
from src.retrieval import retriever

def test_empty_query_returns_no_results():
    assert retriever.retrieve("   ")==[]

def test_retrieval_returns_score_and_page_metadata(monkeypatch):
    class FakeStore:
        def similarity_search(self, query, k=None, filter=None):
            return [(SimpleNamespace(page_content="Attendance is 75%",metadata={"source":"rules.pdf","page":3,"document_id":"doc1","index_version":"v1"}),0.88)]
    class FakeDB:
        def list_documents(self):
            return [{"document_id":"doc1","index_version":"v1","status":"indexed"}]
    monkeypatch.setattr(retriever,"get_db",lambda:FakeDB())
    monkeypatch.setattr(retriever,"get_vector_store",lambda:FakeStore())
    result=retriever.retrieve("attendance",top_k=2,document_ids=["doc1"])
    assert result[0]["score"]==0.88 and result[0]["page"]==3 and result[0]["source"]=="rules.pdf"
