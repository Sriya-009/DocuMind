from src.retrieval.retriever import fuse_results
def test_keyword_only_candidate_survives_rrf():
    semantic=[{"document_id":"doc1","source":"policy.pdf","page":1,"content":"Attendance rule","semantic_score":0.8}]
    keyword=[{"document_id":"doc1","source":"policy.pdf","page":1,"content":"Attendance rule","keyword_rank":1},
             {"document_id":"doc2","source":"exact.pdf","page":4,"content":"Exact code ABC-123","keyword_rank":2}]
    fused=fuse_results(semantic,keyword,top_k=10)
    assert len(fused)==2
    assert fused[0]["semantic_rank"]==1 and fused[0]["keyword_rank"]==1
    assert any(x["source"]=="exact.pdf" for x in fused)
def test_rrf_does_not_compare_raw_score_scales():
    semantic=[{"document_id":"a","source":"a.pdf","page":1,"content":"alpha","semantic_score":0.99}]
    keyword=[{"document_id":"b","source":"b.pdf","page":1,"content":"beta","keyword_rank":1,"keyword_score":-20.0}]
    fused=fuse_results(semantic,keyword,top_k=2)
    scores={x["source"]:x["rrf_score"] for x in fused}
    assert scores["a.pdf"]==scores["b.pdf"]
