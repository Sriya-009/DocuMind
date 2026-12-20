from src.graph.rag_graph import build_rag_graph
def test_graph_generates_when_relevant_docs_exist():
    def retrieval(state): return {"documents":[{"content":"Attendance is 75%.","source":"rules.pdf","page":2,"score":0.9}]}
    def generation(state):
        assert state["retrieval_query"]=="attendance"
        return {"answer":"75%","status":"success"}
    graph=build_rag_graph(retrieval_fn=retrieval,generation_fn=generation)
    result=graph.invoke({"question":"attendance","retry_count":0})
    assert result["answer"]=="75%" and result["sources"][0]["page"]==2
def test_graph_returns_no_evidence_after_retry():
    calls={"n":0}
    def retrieval(state): calls["n"]+=1; return {"documents":[]}
    def rewrite(state): return {"retrieval_query":"rewritten query","retry_count":state.get("retry_count",0)+1}
    graph=build_rag_graph(retrieval_fn=retrieval,rewrite_fn=rewrite)
    result=graph.invoke({"question":"unknown","retry_count":0})
    assert calls["n"]==2 and result["status"]=="no_evidence"
def test_retrieval_exception_is_handled():
    def retrieval(state): raise RuntimeError("vector store unavailable")
    graph=build_rag_graph(retrieval_fn=retrieval)
    result=graph.invoke({"question":"test","retry_count":0})
    assert result["status"]=="error" and "retrieval failed" in result["error"].lower()

def test_invalid_empty_question_routes_to_error():
    graph=build_rag_graph()
    result=graph.invoke({"question":"   ","retry_count":0})
    assert result["status"]=="error" and "cannot be empty" in result["error"].lower()

def test_low_relevance_score_is_not_used_as_evidence():
    def retrieval(state): return {"documents":[{"content":"unrelated","source":"other.pdf","page":1,"score":0.01}]}
    def rewrite(state): return {"retrieval_query":"rewritten","retry_count":state.get("retry_count",0)+1}
    graph=build_rag_graph(retrieval_fn=retrieval,rewrite_fn=rewrite)
    result=graph.invoke({"question":"attendance","retry_count":0})
    assert result["status"]=="no_evidence" and result["sources"]==[]
