from src.evaluation.evaluator import precision_at_k,mean_reciprocal_rank,ndcg_at_k,unsupported_claim_rate
def test_retrieval_metrics_known_values():
    assert precision_at_k(["a","x","b"],["a","b"],3)==2/3
    assert mean_reciprocal_rank(["x","b"],["b"])==0.5
    assert ndcg_at_k(["a","b"],{"a":1,"b":1},2)==1.0
def test_unsupported_claim_rate():
    assert unsupported_claim_rate([{"supported":True},{"supported":False}])==0.5
