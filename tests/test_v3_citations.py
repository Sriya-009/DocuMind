from src.generation.citation_validator import validate_citations,attach_claim_citations
def test_citations_must_be_from_retrieved_sources():
    docs=[{"source":"Academic_Policy.pdf","page":12,"content":"Credits are required."}]
    good="The policy requires credits [Source: Academic_Policy.pdf, page 12]."
    bad="The policy requires credits [Source: Secret.pdf, page 99]."
    assert validate_citations(good,docs)["valid"] is True
    assert validate_citations(bad,docs)["valid"] is False
def test_claims_get_ids_and_only_retrieved_citations():
    docs=[{"source":"Academic_Policy.pdf","page":12,"content":"Required credits."}]
    claims=attach_claim_citations([{"claim":"Credits are required.","supported":True,"evidence_ids":[1]}],docs)
    assert claims[0]["claim_id"]=="claim_1"
    assert claims[0]["citations"][0]["page"]==12
    assert attach_claim_citations([{"claim":"Not supported","supported":True,"evidence_ids":[3]}],docs)[0]["supported"] is False
