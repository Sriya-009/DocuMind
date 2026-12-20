from src.graph.routing import after_relevance,after_generation,after_verification
def test_relevance_retry_is_bounded(monkeypatch):
    assert after_relevance({"relevance_grade":"irrelevant","retry_count":0})=="rewrite"
    assert after_relevance({"relevance_grade":"irrelevant","retry_count":1})=="fallback"
    assert after_relevance({"status":"error"})=="error"
def test_generation_and_verification_routes():
    assert after_generation({"status":"generated"})=="verify"
    assert after_generation({"status":"error"})=="error"
    assert after_verification({"status":"success"})=="end"
