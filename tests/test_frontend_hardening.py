"""Static frontend contracts that can run without installing Streamlit."""
from pathlib import Path
import ast

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _app_source():
    return APP_PATH.read_text(encoding="utf-8")


def test_streamlit_entrypoint_parses_as_python():
    ast.parse(_app_source())


def test_ai_workspace_is_the_default_tab_and_layout_is_responsive():
    source = _app_source()
    assert 'st.tabs(["✦ AI workspace","Overview"' in source
    assert "@media(max-width:800px)" in source


def test_source_extraction_and_pdf_preview_are_cached():
    source = _app_source()
    assert "def _cached_document_pages" in source
    assert "def _cached_pdf_page" in source
    assert source.count("@st.cache_data") >= 2


def test_large_original_and_conversation_exports_are_lazy():
    source = _app_source()
    assert 'lambda p=str(path):Path(p).read_bytes()' in source
    assert 'lambda p=source_file_path:Path(p).read_bytes()' in source
    assert 'lambda cid=conversation_id_for_export:export_conversation_markdown(cid)' in source
    assert 'lambda cid=conversation_id_for_export:export_conversation_pdf(cid)' in source


def test_rag_request_and_regeneration_have_exception_handling():
    source = _app_source()
    assert 'log.exception("RAG request failed for conversation %s"' in source
    assert 'log.exception("RAG regeneration failed for conversation %s"' in source


def test_document_library_has_type_status_filters_and_delete_confirmation():
    source = _app_source()
    assert 'File type' in source and 'Processing status' in source
    assert 'Confirm delete' in source and 'This cannot be undone.' in source
    assert 'exceeds the {settings.max_upload_mb} MB upload limit' in source

