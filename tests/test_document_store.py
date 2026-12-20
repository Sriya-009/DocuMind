from src.database.document_store import DocumentStore
def test_conversation_persistence(tmp_path):
    db=DocumentStore(tmp_path/"test.sqlite")
    db.add_message("c1","user","hello"); db.add_message("c1","assistant","hi",[])
    msgs=db.get_messages("c1")
    assert [m["content"] for m in msgs]==["hello","hi"]
