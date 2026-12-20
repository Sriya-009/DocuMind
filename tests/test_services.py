import hashlib
from src.database.document_store import DocumentStore
from src import services

def test_duplicate_hash_lookup(tmp_path):
    db=DocumentStore(tmp_path/"db.sqlite")
    digest=hashlib.sha256(b"x").hexdigest()
    db.add_document({"document_id":"d"*32,"filename":"a.pdf","sha256":digest,"stored_path":"/tmp/a.pdf","page_count":1,"chunk_count":1})
    assert db.get_document_by_hash(digest)["document_id"]=="d"*32

def test_document_deletion_removes_vector_file_and_metadata(tmp_path, monkeypatch):
    stored=tmp_path/"a.pdf"; stored.write_bytes(b"pdf")
    db=DocumentStore(tmp_path/"db.sqlite")
    db.add_document({"document_id":"d"*32,"filename":"a.pdf","sha256":hashlib.sha256(b"pdf").hexdigest(),"stored_path":str(stored),"page_count":1,"chunk_count":1})
    class FakeVectors:
        deleted=False
        def delete_document(self, doc_id): self.deleted=(doc_id=="d"*32)
    vectors=FakeVectors(); monkeypatch.setattr(services,"get_db",lambda:db); monkeypatch.setattr(services,"get_vector_store",lambda:vectors)
    assert services.delete_document("d"*32) is True
    assert vectors.deleted and not stored.exists() and db.get_document("d"*32) is None
