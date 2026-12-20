from src.generation.rag_chain import generate_answer, validate_citations

def test_generation_refuses_empty_evidence():
    assert "couldn't find" in generate_answer("question","question",[]).lower()

def test_citation_validator_keeps_only_real_document_pages():
    docs=[{"source":"rules.pdf","page":2,"content":"Attendance is 75%"}]
    text="Attendance is 75% [Source: rules.pdf, page 2]. Fee is due [Source: fake.pdf, page 99]."
    cleaned=validate_citations(text,docs)
    assert "rules.pdf, page 2" in cleaned
    assert "fake.pdf" not in cleaned

def test_missing_gemini_key_has_actionable_error(monkeypatch):
    from src.generation import llm
    from types import SimpleNamespace
    monkeypatch.setattr(llm,"settings",SimpleNamespace(gemini_api_key="", gemini_model="gemini-2.0-flash"))
    try:
        llm.get_llm.cache_clear()
        llm.get_llm()
        assert False, "Expected missing API key error"
    except RuntimeError as exc:
        assert "GEMINI_API_KEY" in str(exc)
    finally:
        llm.get_llm.cache_clear()
