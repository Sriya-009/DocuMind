from __future__ import annotations
import json, sqlite3, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import pytest

def test_pdf_merge_uses_real_newlines_and_suppresses_duplicate_lines():
    from src.ingestion.pdf_loader import _merge_text_without_duplicates
    value=_merge_text_without_duplicates(
        "Selectable policy text.\nMinimum credits are 120.",
        "Selectable policy text.\nMinimum credits are 120.\nAttendance is 75%.")
    assert "Selectable policy text." in value
    assert value.count("Selectable policy text.")==1
    assert "\n" in value and "\\n" not in value
    assert "Attendance is 75%." in value

def test_ocr_line_reconstruction_preserves_columns_and_confidence():
    from src.ingestion.pdf_loader import _reconstruct_ocr_lines
    data={"text":["Left","column","Right","column"],"conf":["90","80","85","95"],
        "block_num":[1,1,2,2],"par_num":[1,1,1,1],"line_num":[1,1,1,1]}
    text,confidence=_reconstruct_ocr_lines(data)
    assert text=="Left column\nRight column"
    assert confidence==87.5

def test_ocr_normalization_uses_word_boundaries():
    from src.ingestion.pdf_loader import _normalize_ocr_line
    assert _normalize_ocr_line("Policy 2025!")=="policy 2025"

def test_docx_nested_table_and_heading_location(tmp_path):
    from docx import Document
    from src.ingestion.document_loader import load_document
    doc=Document()
    doc.add_heading("Admissions",level=1)
    doc.add_heading("Eligibility",level=2)
    table=doc.add_table(rows=1,cols=1)
    table.cell(0,0).text="Outer cell"
    nested=table.cell(0,0).add_table(rows=1,cols=1)
    nested.cell(0,0).text="Nested table value"
    from io import BytesIO
    stream=BytesIO();doc.save(stream)
    pages=load_document(stream.getvalue(),"policy.docx")
    combined="\n".join(p["text"] for p in pages)
    assert "# Admissions" in combined
    assert "## Eligibility" in combined
    assert "Nested table value" in combined
    assert any(str(p.get("source_location","")).startswith("Table") for p in pages)

def test_csv_tab_delimiter_is_detected_as_tab():
    from src.ingestion.document_loader import load_document
    pages=load_document(b"Name\tScore\nAsha\t95\nRavi\t88\n","scores.csv")
    assert len(pages)==1
    assert "Asha" in pages[0]["text"] and "95" in pages[0]["text"]
    assert "CSV rows 1-2" in pages[0]["source_location"]

def test_xlsx_formula_missing_cache_and_format_metadata():
    from openpyxl import Workbook
    from io import BytesIO
    from src.ingestion.document_loader import load_document
    book=Workbook();sheet=book.active;sheet.title="Fees"
    sheet.append(["Fee","Formula"]);sheet.append([45000,"=A2*1.18"])
    sheet["A2"].number_format='"₹"#,##0'
    stream=BytesIO();book.save(stream)
    pages=load_document(stream.getvalue(),"fees.xlsx")
    text="\n".join(p["text"] for p in pages)
    assert "Sheet: Fees" in text
    assert "Rows 2-2" in text
    assert "formula: =A2*1.18" in text
    assert "cached value unavailable" in text
    assert "format:" in text

def _make_backup_tree(root, docs):
    (root/"chroma_db").mkdir(parents=True);(root/"uploads").mkdir()
    c=sqlite3.connect(root/"chroma_db"/"chroma.sqlite3")
    c.execute("CREATE TABLE dummy(id INTEGER)");c.commit();c.close()
    db=root/"documind.sqlite3";c=sqlite3.connect(db)
    c.executescript("""
      CREATE TABLE documents(document_id TEXT PRIMARY KEY,filename TEXT,sha256 TEXT,stored_path TEXT,
        pending_upload_path TEXT,status TEXT,index_version TEXT,chunk_count INTEGER);
      CREATE TABLE document_chunks(chunk_id TEXT PRIMARY KEY,document_id TEXT,filename TEXT,page INTEGER,
        content TEXT,version TEXT,created_at TEXT,source_location TEXT,sheet TEXT,row_start INTEGER,row_end INTEGER);
      CREATE VIRTUAL TABLE document_chunks_fts USING fts5(chunk_id UNINDEXED,document_id UNINDEXED,
        filename UNINDEXED,page UNINDEXED,content);
    """)
    entries=[]
    for doc_id,stored,pending in docs:
        c.execute("INSERT INTO documents VALUES(?,?,?,?,?,?,?,?)",
            (doc_id,Path(stored).name,"hash-"+doc_id,stored,pending,"indexed","v1",0))
        for column,raw in (("stored_path",stored),("pending_upload_path",pending)):
            if not raw:continue
            name=f"{doc_id}_{column}_{Path(raw).name}"
            backup_rel="uploads/"+name
            (root/backup_rel).write_text(doc_id+column,encoding="utf-8")
            import hashlib
            digest=hashlib.sha256((root/backup_rel).read_bytes()).hexdigest()
            entries.append({"document_id":doc_id,"column":column,"original_path":raw,
                "backup_path":backup_rel,"sha256":digest})
    c.commit();c.close()
    (root/"manifest.json").write_text(json.dumps({"sqlite_file":"documind.sqlite3",
        "chroma_directory":"chroma_db","uploads_directory":"uploads","source_files":entries}))
    return entries

def test_backup_manifest_requires_every_sqlite_path(tmp_path,monkeypatch):
    import src.database.backup as backup
    root=tmp_path/"snapshot";root.mkdir()
    _make_backup_tree(root,[("doc_a","/uploads/report.pdf",None)])
    monkeypatch.setattr(backup,"_validate_chroma_versions",lambda *a:{"active_versions_checked":0})
    manifest=json.loads((root/"manifest.json").read_text())
    manifest["source_files"]=[]
    (root/"manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError,match="no manifest entry"):
        backup.validate_application_backup(root)

def test_restore_duplicate_names_and_pending_upload_mapping(tmp_path,monkeypatch):
    import src.database.backup as backup
    import sys, types
    root=tmp_path/"snapshot";root.mkdir()
    _make_backup_tree(root,[
        ("doc_a","/old/a/report.pdf",None),
        ("doc_b","/old/b/report.pdf","/old/b/report.pending")
    ])
    target_chroma=tmp_path/"target_chroma";target_chroma.mkdir()
    target_uploads=tmp_path/"target_uploads";target_uploads.mkdir()
    target_db=tmp_path/"target.sqlite3"
    c=sqlite3.connect(target_db);c.execute("CREATE TABLE keep_me(x)");c.commit();c.close()
    monkeypatch.setattr(backup,"settings",SimpleNamespace(chroma_dir=target_chroma,
        upload_dir=target_uploads,sqlite_path=target_db))
    monkeypatch.setattr(backup,"_validate_chroma_versions",lambda *a:{"active_versions_checked":0})
    monkeypatch.setattr(backup,"_reconcile_restored_storage",lambda *a:{
        "missing_active_vectors":[],"fts_integrity":{"ok":True}})
    result=backup.restore_application_backup(root,application_stopped=True)
    c=sqlite3.connect(target_db)
    rows=c.execute("SELECT document_id,stored_path,pending_upload_path FROM documents ORDER BY document_id").fetchall()
    c.close()
    assert rows[0][1]!=rows[1][1]
    assert Path(rows[0][1]).is_file()
    assert Path(rows[1][1]).is_file() and Path(rows[1][2]).is_file()
    assert result["restored"] is True

def test_interrupted_restore_journal_rolls_back_target(tmp_path):
    from src.database.backup import recover_interrupted_restores
    target=tmp_path/"db.sqlite";target.write_text("new")
    rollback=tmp_path/"db.rollback";rollback.write_text("old")
    journal=tmp_path/".documind-restore-test.json"
    journal.write_text(json.dumps({"targets":[{"target":str(target),"rollback":str(rollback),"had_target":True}],
        "sidecars":[],"stages":[]}))
    recovered=recover_interrupted_restores(tmp_path)
    assert recovered and target.read_text()=="old"
    assert not journal.exists()

def test_storage_lock_serializes_threads(tmp_path):
    from src.database.storage_lock import storage_file_lock
    active=0;maximum=0;guard=threading.Lock()
    def operation():
        nonlocal active,maximum
        with storage_file_lock(tmp_path/"shared.lock"):
            with guard:active+=1;maximum=max(maximum,active)
            time.sleep(0.02)
            with guard:active-=1
    with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(lambda _:operation(),range(10)))
    assert maximum==1

def test_labelled_retrieval_report_and_semantic_judge_are_distinct():
    from src.evaluation.evaluator import labelled_retrieval_report,semantic_answer_judge
    report=labelled_retrieval_report(["a","b"],{"a":2,"b":0,"c":1},k=2,latency_seconds=.12)
    assert report["precision_at_k"]==.5 and report["recall_at_k"]==.5
    class Fake:
        def invoke(self,prompt):
            return '{"faithfulness":0.9,"answer_relevancy":0.8,"context_precision":0.7,"context_recall":0.6}'
    judged=semantic_answer_judge("Q","A",["context"],Fake())
    assert judged["method"]=="llm_judge" and judged["faithfulness"]==.9

def test_claim_dates_and_numbers_must_exist_in_evidence():
    from src.generation.citation_validator import validate_claim_evidence_literals
    result=validate_claim_evidence_literals(
        "The deadline is 12/05/2025 and the fee is ₹45,000.",
        "The deadline is 12/05/2025 and the fee is ₹40,000.")
    assert "2025-05-12" in result["claim_dates"] or "2025-12-05" in result["claim_dates"]
    assert result["valid"] is False
    assert result["missing_literals"]


def test_intent_routing_has_dedicated_summary_and_comparison_paths():
    from src.graph.routing import route_intent,after_document_workflow
    assert route_intent({"intent":"summary"})=="summary"
    assert route_intent({"intent":"comparison"})=="comparison"
    assert route_intent({"intent":"document_question"})=="question"
    assert route_intent({"intent":"summary","status":"error"})=="error"
    assert after_document_workflow({"status":"generated"})=="verify"
    assert after_document_workflow({"status":"error"})=="error"


def test_scanned_pdf_two_columns_and_ruled_table_ocr(monkeypatch):
    import shutil, io
    import fitz
    import pytesseract
    from PIL import Image,ImageDraw,ImageFont
    from types import SimpleNamespace
    from src.ingestion import pdf_loader
    if not shutil.which("tesseract"):
        pytest.skip("Tesseract executable is not installed.")
    width,height=1400,1800
    image=Image.new("RGB",(width,height),"white");draw=ImageDraw.Draw(image)
    font=ImageFont.load_default(size=30);bold=ImageFont.load_default(size=38)
    draw.text((80,60),"SCANNED POLICY 2025",font=bold,fill="black")
    draw.text((80,160),"LEFT COLUMN",font=bold,fill="black")
    draw.text((740,160),"RIGHT COLUMN",font=bold,fill="black")
    left=["Admission opens 12 May 2025.","Attendance requirement is 75 percent.",
          "Application fee is Rs 45000."]
    right=["Scholarship review starts 20 June 2025.","Minimum credits are 120.",
           "Submit all documents before review."]
    for index,line in enumerate(left):draw.text((80,260+index*100),line,font=font,fill="black")
    for index,line in enumerate(right):draw.text((740,260+index*100),line,font=font,fill="black")
    x0,y0,x1,y1=80,850,1320,1500
    draw.rectangle((x0,y0,x1,y1),outline="black",width=4)
    for y in (980,1110,1240,1370):draw.line((x0,y,x1,y),fill="black",width=3)
    draw.line((700,y0,700,y1),fill="black",width=3)
    for index,(name,value) in enumerate([("Category","Amount"),("Tuition","45000"),
        ("Library","2500"),("Lab","3500"),("Total","51000")]):
        y=y0+35+index*125
        draw.text((110,y),name,font=font,fill="black")
        draw.text((760,y),value,font=font,fill="black")
    stream=io.BytesIO();image.save(stream,format="PNG")
    doc=fitz.open();page=doc.new_page(width=595,height=842);page.insert_image(page.rect,stream=stream.getvalue())
    pdf_bytes=doc.tobytes();doc.close()
    monkeypatch.setattr(pdf_loader,"settings",SimpleNamespace(max_upload_mb=25,max_pdf_pages=5,
        ocr_enabled=True,ocr_max_pixels=4000000,ocr_max_memory_mb=128,
        ocr_timeout_seconds=30,ocr_min_confidence=40))
    pages=pdf_loader.load_pdf(pdf_bytes,"scanned_policy.pdf")
    extracted=pages[0]["text"].casefold()
    assert "admission opens" in extracted
    assert "scholarship review" in extracted
    assert "total" in extracted and "51000" in extracted
    assert pages[0]["ocr_used"] is True
    assert pages[0]["ocr_confidence"] is not None


def test_restore_failure_rolls_back_all_existing_targets(tmp_path,monkeypatch):
    import src.database.backup as backup
    root=tmp_path/"snapshot";root.mkdir()
    _make_backup_tree(root,[("doc_a","/old/report.pdf",None)])
    target_chroma=tmp_path/"chroma";target_chroma.mkdir();(target_chroma/"keep.txt").write_text("old-chroma")
    target_uploads=tmp_path/"uploads";target_uploads.mkdir();(target_uploads/"keep.txt").write_text("old-upload")
    target_db=tmp_path/"current.sqlite3";c=sqlite3.connect(target_db)
    c.execute("CREATE TABLE old_state(value TEXT)");c.execute("INSERT INTO old_state VALUES('preserve')")
    c.commit();c.close()
    monkeypatch.setattr(backup,"settings",SimpleNamespace(chroma_dir=target_chroma,
        upload_dir=target_uploads,sqlite_path=target_db))
    calls={"count":0}
    def validate_versions(*args):
        calls["count"]+=1
        if calls["count"]>1:raise RuntimeError("simulated post-install Chroma mismatch")
        return {"active_versions_checked":0}
    monkeypatch.setattr(backup,"_validate_chroma_versions",validate_versions)
    with pytest.raises(RuntimeError,match="post-install"):
        backup.restore_application_backup(root,application_stopped=True)
    assert (target_chroma/"keep.txt").read_text()=="old-chroma"
    assert (target_uploads/"keep.txt").read_text()=="old-upload"
    c=sqlite3.connect(target_db)
    assert c.execute("SELECT value FROM old_state").fetchone()[0]=="preserve"
    c.close()


def test_concurrent_ingestion_lease_has_single_owner(tmp_path):
    from src.database.document_store import DocumentStore
    store=DocumentStore(tmp_path/"leases.sqlite3")
    staging=tmp_path/"upload.staging";staging.write_text("pending")
    def acquire(index):
        return store.acquire_ingestion_lock("a"*32,"report.txt","digest",staging,f"token-{index}")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(acquire,range(8)))
    assert results.count("a"*32)==1
    assert results.count(False)==7

def test_concurrent_deletion_claim_has_single_winner(tmp_path):
    from src.database.document_store import DocumentStore
    store=DocumentStore(tmp_path/"deletion.sqlite3")
    source=tmp_path/"source.txt";source.write_text("document")
    store.set_document_status("b"*32,"source.txt","digest",source,"indexed")
    def claim(_):
        try:return bool(store.claim_document_deletion("b"*32))
        except RuntimeError:return False
    with ThreadPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(claim,range(8)))
    assert results.count(True)==1
    assert results.count(False)==7


def test_cleanup_removes_orphaned_final_upload_but_keeps_referenced_file(tmp_path,monkeypatch):
    import src.services as services
    upload_dir=tmp_path/"uploads";upload_dir.mkdir()
    active=upload_dir/("c"*32+"_"+"d"*32+"_active.pdf");active.write_text("active")
    orphan=upload_dir/("e"*32+"_"+"f"*32+"_orphan.pdf");orphan.write_text("orphan")
    unknown=upload_dir/"user-created-file.txt";unknown.write_text("keep")
    class FakeDB:
        def list_documents(self):return [{"stored_path":str(active),"pending_upload_path":""}]
    monkeypatch.setattr(services,"settings",SimpleNamespace(upload_dir=upload_dir,
        ensure_directories=lambda:None))
    monkeypatch.setattr(services,"get_db",lambda:FakeDB())
    removed=services.cleanup_orphan_uploads(grace_seconds=0)
    assert orphan.name in removed and not orphan.exists()
    assert active.exists() and unknown.exists()


def test_office_archive_path_traversal_is_rejected():
    import io,zipfile
    from src.services import _validate_document_bytes
    payload=io.BytesIO()
    with zipfile.ZipFile(payload,"w") as archive:
        archive.writestr("[Content_Types].xml","<Types/>")
        archive.writestr("word/document.xml","<document/>")
        archive.writestr(r"..\\evil.txt","malicious")
    with pytest.raises(ValueError,match="unsafe"):
        _validate_document_bytes("malicious.docx",payload.getvalue())

def test_chroma_active_version_validation_and_fts_reconciliation(tmp_path,monkeypatch):
    import sys,types
    import src.database.backup as backup
    db_path=tmp_path/"db.sqlite";con=sqlite3.connect(db_path)
    con.executescript("""
      CREATE TABLE documents(document_id TEXT, status TEXT, index_version TEXT, chunk_count INTEGER);
      INSERT INTO documents VALUES('doc-a','indexed','v1',1);
      CREATE TABLE document_chunks(chunk_id TEXT,document_id TEXT,version TEXT,content TEXT);
      INSERT INTO document_chunks VALUES('chunk-a','doc-a','v1','evidence');
      CREATE VIRTUAL TABLE document_chunks_fts USING fts5(chunk_id UNINDEXED,document_id UNINDEXED,
        filename UNINDEXED,page UNINDEXED,content);
      INSERT INTO document_chunks_fts VALUES('chunk-a','doc-a','file.pdf',1,'evidence');
    """)
    con.commit();con.close()
    class Collection:
        def __init__(self):
            self.records=[("v1",{"document_id":"doc-a","index_version":"v1"}),
                          ("orphan",{"document_id":"missing","index_version":"old"})]
            self.deleted=[]
        def get(self,include=None):
            return {"ids":[x[0] for x in self.records],"metadatas":[x[1] for x in self.records]}
        def delete(self,ids):
            self.deleted.extend(ids);self.records=[x for x in self.records if x[0] not in ids]
    collection=Collection()
    class Client:
        def get_collection(self,name):return collection
    fake=types.ModuleType("chromadb");fake.PersistentClient=lambda path:Client()
    monkeypatch.setitem(sys.modules,"chromadb",fake)
    chroma_path=tmp_path/"chroma";chroma_path.mkdir()
    report=backup._validate_chroma_versions(db_path,chroma_path)
    assert report["active_versions_checked"]==1
    reconciled=backup._reconcile_restored_storage(db_path,chroma_path)
    assert reconciled["orphan_vectors_removed"]==1
    assert collection.deleted==["orphan"]
    assert reconciled["fts_integrity"]["ok"] is True

def test_rrf_deduplicates_identical_passages_across_documents():
    from src.retrieval.retriever import fuse_results
    items=[
        {"document_id":"doc-a","chunk_id":"a","source":"a.pdf","page":1,"content":"same policy passage"},
        {"document_id":"doc-b","chunk_id":"b","source":"b.pdf","page":4,"content":"same policy passage"},
    ]
    fused=fuse_results(items,[],top_k=10)
    assert len(fused)==1
    assert len(fused[0]["duplicate_sources"])==2

def test_cross_encoder_sigmoid_calibration(monkeypatch):
    import src.retrieval.reranker as reranker
    class FakeModel:
        def predict(self,pairs,show_progress_bar=False):return [-2.0,2.0]
    monkeypatch.setattr(reranker,"settings",SimpleNamespace(reranker_enabled=True,
        reranker_score_calibration="sigmoid",retrieval_top_k=2))
    monkeypatch.setattr(reranker,"_model",lambda:FakeModel())
    ranked=reranker.rerank("query",[{"content":"low"},{"content":"high"}],top_n=2)
    assert ranked[0]["content"]=="high"
    assert ranked[0]["rerank_raw_score"]==2.0
    assert 0.88<ranked[0]["rerank_score"]<0.89


def test_deduplicated_passage_keeps_all_source_citations():
    from src.generation.citation_validator import attach_claim_citations,validate_claim_level_citations
    evidence=[{"source":"a.pdf","page":1,"content":"Attendance is 75 percent.",
        "duplicate_sources":[{"source":"b.pdf","page":4,"document_id":"doc-b"}]}]
    claims=attach_claim_citations([{"claim":"Attendance is 75 percent","supported":True,"evidence_ids":[1]}],evidence)
    answer=("Attendance is 75 percent. [Source: a.pdf, page 1] "
            "[Source: b.pdf, page 4]")
    result=validate_claim_level_citations(answer,evidence,claims,
        [{"sentence":answer,"claim_ids":[claims[0]["claim_id"]]}])
    assert result["valid"] is True
    assert len(claims[0]["citations"])==2


def _import_vector_store_with_optional_dependencies_stubbed(monkeypatch):
    import sys, types
    langchain_chroma=types.ModuleType("langchain_chroma")
    langchain_chroma.Chroma=object
    langchain_huggingface=types.ModuleType("langchain_huggingface")
    langchain_huggingface.HuggingFaceEmbeddings=object
    monkeypatch.setitem(sys.modules,"langchain_chroma",langchain_chroma)
    monkeypatch.setitem(sys.modules,"langchain_huggingface",langchain_huggingface)
    import src.database.vector_store as module
    return module


def test_chroma_snapshot_persist_failure_aborts_and_preserves_previous(tmp_path, monkeypatch):
    module=_import_vector_store_with_optional_dependencies_stubbed(monkeypatch)
    source=tmp_path/"source";source.mkdir();(source/"chroma.sqlite3").write_bytes(b"source")
    target=tmp_path/"backup";target.mkdir();(target/"valid.marker").write_text("previous")
    store=module.VectorStore.__new__(module.VectorStore)
    store.persist_directory=source;store.collection_name="documind_documents"
    class Client:
        def persist(self):raise OSError("disk write failed")
    store.store=SimpleNamespace(_client=Client())
    with pytest.raises(RuntimeError,match="persistence failed"):
        store.snapshot(target)
    assert (target/"valid.marker").read_text()=="previous"


def test_chroma_snapshot_validates_copy_before_replacing_target(tmp_path, monkeypatch):
    module=_import_vector_store_with_optional_dependencies_stubbed(monkeypatch)
    source=tmp_path/"source";source.mkdir();(source/"chroma.sqlite3").write_text("source")
    target=tmp_path/"backup";target.mkdir();(target/"valid.marker").write_text("previous")
    store=module.VectorStore.__new__(module.VectorStore)
    store.persist_directory=source;store.collection_name="documind_documents"
    store.store=SimpleNamespace(_client=SimpleNamespace())
    monkeypatch.setattr(module.VectorStore,"_validate_snapshot_directory",
        lambda *_: (_ for _ in ()).throw(RuntimeError("bad copied snapshot")))
    with pytest.raises(RuntimeError,match="bad copied snapshot"):
        store.snapshot(target)
    assert (target/"valid.marker").read_text()=="previous"


def test_backup_failure_writes_manifest_and_preserves_previous(tmp_path, monkeypatch):
    import src.database.backup as backup
    previous=tmp_path/"application";previous.mkdir()
    (previous/"manifest.json").write_text('{"status":"success"}')
    class FakeLock:
        def __enter__(self):return self
        def __exit__(self,*args):return False
    class FakeDB:
        def list_documents(self):return []
    class FakeVector:
        def snapshot(self,destination):raise RuntimeError("chroma snapshot broken")
    import src.services as services
    monkeypatch.setattr(services,"get_vector_store",lambda:FakeVector())
    monkeypatch.setattr(services,"get_db",lambda:FakeDB())
    monkeypatch.setattr(services,"STORAGE_COORDINATION_LOCK",FakeLock())
    monkeypatch.setattr(backup,"_backup_database_unlocked",lambda path: Path(path).write_text("db") or Path(path))
    monkeypatch.setattr(backup,"_validate_sqlite_application",lambda *_:{})
    with pytest.raises(RuntimeError,match="chroma snapshot broken"):
        backup.backup_application(previous)
    assert json.loads((previous/"manifest.json").read_text())["status"]=="success"
    failures=list(tmp_path.glob("application.failed-*.manifest.json"))
    assert len(failures)==1
    failure=json.loads(failures[0].read_text())
    assert failure["status"]=="failed" and "chroma snapshot broken" in failure["failure_reason"]


def test_bounded_graph_executor_applies_backpressure_until_timed_out_work_finishes():
    from src.graph.bounded_executor import BoundedExecutor
    from threading import Event
    executor=BoundedExecutor(max_workers=1,max_pending=0)
    started=Event();release=Event()
    def blocked():
        started.set();release.wait(2);return "finished"
    try:
        first=executor.submit(blocked)
        assert first is not None and started.wait(1)
        # A caller timing out/cancelling does not free a running worker's capacity.
        assert executor.submit(lambda: "must-not-run") is None
        release.set()
        assert first.result(timeout=1)=="finished"
        second=executor.submit(lambda: "accepted-after-completion")
        assert second is not None and second.result(timeout=1)=="accepted-after-completion"
    finally:
        release.set();executor.shutdown(wait=True)
