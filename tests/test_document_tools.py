def test_summarizer_requires_valid_pdf():
    from src.generation.document_tools import summarize_pdf
    import pytest
    with pytest.raises(Exception):
        summarize_pdf("/definitely/missing/file.pdf")
