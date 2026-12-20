from src.graph.rag_graph import build_rag_graph


def test_graph_factory_without_checkpointing_supports_direct_invoke():
    graph = build_rag_graph(
        retrieval_fn=lambda state: {"documents": [{"content": "Attendance is 75%.",
            "source": "rules.pdf", "page": 2, "score": 0.9}]},
        generation_fn=lambda state: {"answer": "75%", "status": "success"},
    )
    result = graph.invoke({"question": "attendance", "retry_count": 0})
    assert result
