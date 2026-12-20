from __future__ import annotations
import io, zipfile
import pytest

def test_project_version_is_v342():
    text=(__import__("pathlib").Path(__file__).parents[1]/"pyproject.toml").read_text()
    assert 'version = "3.4.2"' in text

def test_location_based_citation_coverage():
    from src.evaluation.evaluator import citation_coverage
    answer="Revenue increased by 12% [Source: report.xlsx, location: Sheet Sales, rows 2-8]"
    sources=[{"source":"report.xlsx","source_location":"Sheet Sales, rows 2-8"}]
    assert citation_coverage(answer,sources)==1.0

def test_location_citation_must_match():
    from src.evaluation.evaluator import citation_coverage
    answer="Revenue increased by 12% [Source: report.xlsx, location: Sheet Sales, rows 2-8]"
    sources=[{"source":"report.xlsx","source_location":"Sheet Sales, rows 9-12"}]
    assert citation_coverage(answer,sources)==0.0

def test_threshold_calibration_uses_labelled_scores():
    from src.evaluation.evaluator import calibrate_threshold
    result=calibrate_threshold([(0.9,True),(0.8,True),(0.2,False),(0.1,False)])
    assert result["threshold"]==0.8
    assert result["value"]==1.0

def test_retrieval_comparison_reports_before_and_after():
    from src.evaluation.evaluator import retrieval_comparison
    result=retrieval_comparison(["bad","good"],["good","bad"],["good"],k=1)
    assert result["after"]["precision_at_k"]>result["before"]["precision_at_k"]

def test_identifier_query_expansion():
    from src.retrieval.search import _query_variants
    variants=_query_variants("What is KLU-2028 admission policy?")
    assert '"KLU-2028"' in variants

def test_office_zip_signature_and_package_validation(monkeypatch):
    from src.services import _validate_document_bytes
    from src.config import settings
    settings.ensure_directories()
    data=io.BytesIO()
    with zipfile.ZipFile(data,"w") as z:
        z.writestr("[Content_Types].xml","<Types/>")
        z.writestr("word/document.xml","<document/>")
    _validate_document_bytes("valid.docx",data.getvalue())
    with pytest.raises(ValueError):
        _validate_document_bytes("bad.docx",b"not a zip")

def test_office_zip_bomb_ratio_rejected():
    from src.services import _validate_document_bytes
    data=io.BytesIO()
    with zipfile.ZipFile(data,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml","0"*100000)
        z.writestr("word/document.xml","0"*100000)
    with pytest.raises(ValueError):
        _validate_document_bytes("bomb.docx",data.getvalue())


def test_full_restore_requires_stopped_application():
    from src.database.backup import restore_application_backup
    with pytest.raises(RuntimeError):
        restore_application_backup("missing-backup",application_stopped=False)
