from src.database.document_store import DocumentStore
def test_ingestion_lock_is_atomic(tmp_path):
    db=DocumentStore(tmp_path/"lock.sqlite")
    one=db.acquire_ingestion_lock("a"*32,"policy.pdf","digest","/tmp/policy.pdf","token-1")
    two=db.acquire_ingestion_lock("b"*32,"policy.pdf","digest","/tmp/policy.pdf","token-2")
    assert one=="a"*32
    assert two is False
def test_keyword_index_and_document_filter(tmp_path):
    db=DocumentStore(tmp_path/"fts.sqlite")
    db.add_document({"document_id":"a"*32,"filename":"policy.pdf","sha256":"digest-a","stored_path":"/tmp/policy.pdf","page_count":1,"chunk_count":1})
    db.add_document({"document_id":"b"*32,"filename":"other.pdf","sha256":"digest-b","stored_path":"/tmp/other.pdf","page_count":1,"chunk_count":1})
    db.replace_chunks("a"*32,"policy.pdf","v1",[{"chunk_id":"c1","page":2,"content":"Attendance must remain above seventy five percent."}])
    db.replace_chunks("b"*32,"other.pdf","v1",[{"chunk_id":"c2","page":1,"content":"Library opening hours are listed here."}])
    db.update_document("a"*32,index_version="v1")
    db.update_document("b"*32,index_version="v1")
    hits=db.keyword_search("attendance 75 percent",limit=5,document_ids=["a"*32])
    assert hits and hits[0]["document_id"]=="a"*32 and hits[0]["page"]==2
    assert all(x["document_id"]!="b"*32 for x in hits)
def test_conversation_rename_and_update_last_message(tmp_path):
    db=DocumentStore(tmp_path/"chat.sqlite")
    db.add_message("chat1","user","Question")
    db.add_message("chat1","assistant","Old answer")
    db.rename_conversation("chat1","Policy review")
    assert db.update_last_assistant_message("chat1","Updated answer",[]) is True
    assert db.get_messages("chat1")[-1]["content"]=="Updated answer"
    assert db.list_conversations()[0]["title"]=="Policy review"
def test_chunk_version_rollback_keeps_old_version(tmp_path):
    db=DocumentStore(tmp_path/"versions.sqlite")
    db.replace_chunks("a"*32,"policy.pdf","old",[{"chunk_id":"old1","page":1,"content":"old policy text"}])
    db.replace_chunks("a"*32,"policy.pdf","staged",[{"chunk_id":"new1","page":1,"content":"new policy text"}])
    db.delete_chunk_version("a"*32,"staged")
    with db.connect() as c:
        rows=c.execute("SELECT chunk_id FROM document_chunks WHERE document_id=?",("a"*32,)).fetchall()
    assert [r["chunk_id"] for r in rows]==["old1"]

def test_activation_requires_current_lock_token(tmp_path):
    db=DocumentStore(tmp_path/"activate.sqlite")
    db.acquire_ingestion_lock("c"*32,"guide.pdf","digest-c","/tmp/guide.pdf","owner-1")
    assert db.refresh_ingestion_lock("c"*32,"owner-1") is True
    import pytest
    with pytest.raises(RuntimeError,match="lock was lost"):
        db.activate_document({"document_id":"c"*32,"filename":"guide.pdf","sha256":"digest-c",
            "stored_path":"/tmp/new.pdf","page_count":1,"chunk_count":1,"index_version":"v1"},"wrong-owner")
    assert db.set_document_status("c"*32,"guide.pdf","digest-c","/tmp/guide.pdf","failed","lost",token="wrong-owner") is False
    assert db.get_document("c"*32)["status"]=="processing"
