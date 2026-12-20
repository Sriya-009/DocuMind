"""Graph behavior tests use injected nodes; requires LangGraph dependency."""
from src.graph.rag_graph import build_rag_graph

def test_graph_retries_then_returns_no_evidence():
    calls={"n":0}
    def retrieve(state):
        calls["n"]+=1
        return {"documents":[]}
    def rewrite(state):
        return {"retrieval_query":"rewritten query","retry_count":state.get("retry_count",0)+1}
    graph=build_rag_graph(retrieval_fn=retrieve,rewrite_fn=rewrite)
    result=graph.invoke({"question":"What is the rule?","history":[],"retry_count":0})
    assert result["status"]=="no_evidence"
    assert calls["n"] >= 1

def test_graph_retrieval_exception_fails_closed():
    def retrieve(state):
        raise RuntimeError("vector store unavailable")
    graph=build_rag_graph(retrieval_fn=retrieve)
    result=graph.invoke({"question":"What is the rule?","history":[],"retry_count":1})
    assert result["status"]=="error"
