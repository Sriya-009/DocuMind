from datetime import datetime, timezone, timedelta
import pytest

from src.database.document_store import DocumentStore
from src.graph.routing import after_verification
from src.retrieval.retriever import fuse_results
from src.generation.citation_validator import validate_claim_level_citations


def test_expired_processing_lease_recovers_atomically(tmp_path):
    db=DocumentStore(tmp_path/"recover.sqlite")
    doc_id="a"*32
    db.acquire_ingestion_lock(doc_id,"guide.txt","hash","/tmp/guide.staging","token")
    with db.connect() as con:
        expired=(datetime.now(timezone.utc)-timedelta(minutes=5)).isoformat()
        con.execute("UPDATE documents SET lock_expires_at=? WHERE document_id=?",(expired,doc_id))
    recovered=db.recover_expired_ingestions()
    assert [x["document_id"] for x in recovered]==[doc_id]
    row=db.get_document(doc_id)
    assert row["status"]=="failed"
    assert row["lock_token"]=="" and row["lock_expires_at"]==""


def test_active_lease_is_not_recovered(tmp_path):
    db=DocumentStore(tmp_path/"active.sqlite")
    doc_id="b"*32
    db.acquire_ingestion_lock(doc_id,"guide.txt","hash2","/tmp/guide.staging","token")
    assert db.recover_expired_ingestions()==[]
    assert db.get_document(doc_id)["status"]=="processing"


def test_answer_retry_boundaries(monkeypatch):
    from types import SimpleNamespace
    import src.graph.routing as routing
    monkeypatch.setattr(routing,"settings",SimpleNamespace(max_answer_retries=0))
    assert after_verification({"status":"unverified","answer_retry_count":0})=="fallback"
    monkeypatch.setattr(routing,"settings",SimpleNamespace(max_answer_retries=1))
    assert after_verification({"status":"unverified","answer_retry_count":0})=="regenerate"
    assert after_verification({"status":"unverified","answer_retry_count":1})=="fallback"


def test_partial_retrieval_results_can_be_fused():
    semantic=[{"chunk_id":"same","document_id":"doc","source":"a.pdf","page":1,"content":"The policy starts on Monday.","semantic_rank":1}]
    fused=fuse_results(semantic,[])
    assert len(fused)==1 and fused[0]["content"].startswith("The policy")


def test_hybrid_deduplicates_by_stable_chunk_id():
    semantic=[{"chunk_id":"same","document_id":"doc","source":"a.pdf","page":1,"content":"One passage","semantic_rank":1}]
    keyword=[{"chunk_id":"same","document_id":"doc","source":"a.pdf","page":1,"content":"One passage","keyword_rank":1}]
    assert len(fuse_results(semantic,keyword))==1


def test_claim_citation_must_match_claim_evidence():
    docs=[
        {"source":"handbook.pdf","page":12,"content":"Attendance must be at least 75 percent."},
        {"source":"rules.pdf","page":18,"content":"Students need 120 credits to graduate."},
    ]
    answer="Attendance must be at least 75 percent. [Source: rules.pdf, page 18]"
    claims=[{"claim":"Attendance must be at least 75 percent.",
             "supported":True,"citations":[{"document":"handbook.pdf","page":12}]}]
    result=validate_claim_level_citations(answer,docs,claims)
    assert result["valid"] is False
    assert result["claim_level_valid"] is False


def test_recovery_preserves_new_upload_source(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from pathlib import Path
    import src.services as services
    db=DocumentStore(tmp_path/"services.sqlite")
    upload_dir=tmp_path/"uploads";upload_dir.mkdir()
    source=upload_dir/"doc_recover_guide.txt.staging"
    source.write_text("recoverable source bytes",encoding="utf-8")
    doc_id="e"*32
    db.acquire_ingestion_lock(doc_id,"guide.txt","recover-hash",source,"expired-token")
    with db.connect() as con:
        expired=(datetime.now(timezone.utc)-timedelta(minutes=5)).isoformat()
        con.execute("UPDATE documents SET lock_expires_at=? WHERE document_id=?",(expired,doc_id))
    fake_settings=SimpleNamespace(upload_dir=upload_dir,ensure_directories=lambda:None)
    monkeypatch.setattr(services,"settings",fake_settings)
    monkeypatch.setattr(services,"get_db",lambda:db)
    recovered=services.recover_ingestion()
    row=db.get_document(doc_id)
    assert recovered and row["status"]=="failed"
    assert Path(row["stored_path"]).read_text(encoding="utf-8")=="recoverable source bytes"


def test_reranker_failure_is_reported_and_falls_back(monkeypatch):
    from types import SimpleNamespace
    import src.retrieval.reranker as module
    monkeypatch.setattr(module,"settings",SimpleNamespace(reranker_enabled=True,retrieval_top_k=3,
                                                           reranker_model="model"))
    monkeypatch.setattr(module,"_model",lambda:(_ for _ in ()).throw(RuntimeError("weights unavailable")))
    result=module.rerank("question",[{"content":"passage","rrf_score":0.5}],top_n=1)
    assert result[0]["rerank_status"]=="fallback"
    assert "weights unavailable" in result[0]["rerank_error"]


def test_requirements_has_clean_final_line():
    from pathlib import Path
    text=(Path(__file__).parents[1]/"requirements.txt").read_text()
    assert "psutil>=6\\\\n" not in text
    assert "reportlab>=4.2,<5\\\\n" not in text


def test_claim_citation_requires_explicit_sentence_mapping():
    docs=[{"source":"policy.pdf","page":4,"content":"Attendance must be 75 percent."}]
    claims=[{"claim_id":"claim_1","claim":"Attendance must be 75 percent.","supported":True,
             "citations":[{"document":"policy.pdf","page":4}]}]
    answer="Attendance must be 75 percent. [Source: policy.pdf, page 4]"
    missing=validate_claim_level_citations(answer,docs,claims)
    assert missing["valid"] is False
    mapped=validate_claim_level_citations(answer,docs,claims,[{"sentence":"Attendance must be 75 percent. [Source: policy.pdf, page 4]","claim_ids":["claim_1"]}])
    assert mapped["valid"] is True

def test_relevance_grading_does_not_accept_every_top_k_result(monkeypatch):
    from types import SimpleNamespace, ModuleType
    import sys
    prompts=ModuleType("langchain_core.prompts")
    class _Prompt:
        @classmethod
        def from_messages(cls,*args,**kwargs):return cls()
    prompts.ChatPromptTemplate=_Prompt
    package=ModuleType("langchain_core");package.prompts=prompts
    monkeypatch.setitem(sys.modules,"langchain_core",package)
    monkeypatch.setitem(sys.modules,"langchain_core.prompts",prompts)
    import src.graph.nodes as nodes
    monkeypatch.setattr(nodes,"settings",SimpleNamespace(similarity_threshold=0.7,lexical_threshold=0.6,
                                                           rerank_relevance_threshold=0.5))
    result=nodes.relevance_grade({"documents":[
        {"document_id":"weak","semantic_score":0.1,"keyword_score":0.1,"rerank_rank":1,"rerank_status":"success","rerank_score":-2.0},
        {"document_id":"strong","semantic_score":0.8,"keyword_score":0.1,"rerank_rank":2,"rerank_status":"success","rerank_score":-1.0},
    ]})
    assert result["relevance_grade"]=="relevant"
    assert [d["document_id"] for d in result["documents"]]==["strong"]


def test_cleanup_queue_is_persistent_and_retryable(tmp_path):
    db=DocumentStore(tmp_path/"cleanup.sqlite")
    db.enqueue_cleanup("doc-1","source_file",{"path":"/tmp/old-source"})
    jobs=db.list_cleanup_jobs()
    assert len(jobs)==1 and jobs[0]["job_type"]=="source_file"
    db.fail_cleanup_job(jobs[0]["job_id"],"permission denied")
    updated=db.list_cleanup_jobs()[0]
    assert updated["attempts"]==1 and "permission denied" in updated["last_error"]
    db.finish_cleanup_job(updated["job_id"])
    assert db.list_cleanup_jobs()==[]

def test_reindexing_tombstone_keeps_document_until_cleanup_complete(tmp_path):
    db=DocumentStore(tmp_path/"delete.sqlite")
    doc_id="d"*32
    db.acquire_ingestion_lock(doc_id,"guide.txt","delete-hash","/tmp/guide.txt","token")
    with db.connect() as con:
        con.execute("UPDATE documents SET status='indexed',lock_token='',lock_expires_at='' WHERE document_id=?",(doc_id,))
    record=db.claim_document_deletion(doc_id)
    assert record and db.get_document(doc_id)["status"]=="deleting"
    db.enqueue_cleanup(doc_id,"source_file",{"path":"/tmp/guide.txt"})
    assert db.get_document(doc_id) is not None
