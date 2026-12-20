from __future__ import annotations
import json, sqlite3
from pathlib import Path
from types import SimpleNamespace
import pytest

def test_requirements_langgraph_line_is_not_escaped():
    req=(Path(__file__).parents[1]/"requirements.txt").read_text()
    assert r"\n" not in req
    assert "langgraph>=0.4,<2" in req
    assert "langgraph-checkpoint-sqlite>=2.0" in req

def test_pdf_ocr_merge_deduplicates_native_lines():
    from src.ingestion.pdf_loader import _merge_text_without_duplicates
    merged=_merge_text_without_duplicates("Policy applies to all students.\nMinimum credits: 120.",
        "Policy applies to all students.\nMinimum credits: 120.\nAttendance must be 75%.")
    assert merged.count("Policy applies to all students.")==1
    assert "Attendance must be 75%." in merged

def test_numeric_and_date_query_variants_are_preserved():
    from src.retrieval.search import _query_variants
    variants=_query_variants("What was the fee on 12/05/2025 and amount ₹45,000 for KLU-2028?")
    assert '"12/05/2025"' in variants
    assert '"KLU-2028"' in variants

def test_restore_rejects_invalid_chroma_before_touching_targets(tmp_path,monkeypatch):
    import src.database.backup as backup
    root=tmp_path/"backup";(root/"chroma_db").mkdir(parents=True);(root/"uploads").mkdir()
    (root/"chroma_db"/"chroma.sqlite3").write_text("not sqlite")
    c=sqlite3.connect(root/"documind.sqlite3");c.execute("CREATE TABLE documents(document_id TEXT,stored_path TEXT,pending_upload_path TEXT)");c.commit();c.close()
    (root/"manifest.json").write_text(json.dumps({"sqlite_file":"documind.sqlite3",
        "chroma_directory":"chroma_db","uploads_directory":"uploads","source_files":[]}))
    target_chroma=tmp_path/"target_chroma";target_chroma.mkdir();(target_chroma/"keep").write_text("safe")
    target_uploads=tmp_path/"target_uploads";target_uploads.mkdir()
    target_db=tmp_path/"target.sqlite3";c=sqlite3.connect(target_db);c.execute("CREATE TABLE safe(x)");c.commit();c.close()
    monkeypatch.setattr(backup,"settings",SimpleNamespace(chroma_dir=target_chroma,
        upload_dir=target_uploads,sqlite_path=target_db))
    with pytest.raises(Exception):
        backup.restore_application_backup(root,application_stopped=True)
    assert (target_chroma/"keep").read_text()=="safe"


def test_claim_numeric_literals_must_match_evidence():
    from src.generation.citation_validator import validate_claim_numeric_evidence
    result=validate_claim_numeric_evidence(
        "The attendance requirement is 80 percent.",
        "The attendance requirement is 75 percent.")
    assert result["valid"] is False
    assert result["missing_literals"]==["80%"]


def test_xlsx_workbooks_close_when_extraction_fails(monkeypatch):
    import openpyxl
    from src.ingestion.document_loader import load_document,DocumentLoadError
    closed=[]
    class BrokenRows:
        def __iter__(self):return self
        def __next__(self):raise RuntimeError("simulated workbook read failure")
    class Sheet:
        title="Sheet1"
        def iter_rows(self,**kwargs):return BrokenRows()
    class Book:
        worksheets=[Sheet()]
        def close(self):closed.append(self)
    monkeypatch.setattr(openpyxl,"load_workbook",lambda *a,**k:Book())
    with pytest.raises(DocumentLoadError):
        load_document(b"fake-xlsx","broken.xlsx")
    assert len(closed)==2
