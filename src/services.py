"""Document services with SQLite ingestion locks, staged Chroma writes and rollback."""
from __future__ import annotations
import hashlib,uuid,logging,time,threading,zipfile,io
from pathlib import Path
from src.config import settings
from src.database.storage_lock import serialized_storage_operation
from src.database.document_store import DocumentStore
log=logging.getLogger(__name__)
_store=None;_db=None
# Coordinates the SQLite active-version pointer with Chroma snapshots and deletion commits.
STORAGE_COORDINATION_LOCK=threading.RLock()
def get_db():
    global _db
    if _db is None:_db=DocumentStore()
    return _db
def get_vector_store():
    global _store
    if _store is None:
        from src.database.vector_store import VectorStore
        _store=VectorStore()
    return _store
def _validate_document_bytes(filename,content):
    allowed={".pdf",".docx",".txt",".csv",".xlsx",".pptx"}
    normalized_name=str(filename).replace("\\","/")
    if not normalized_name or normalized_name.startswith("/") or ".." in normalized_name.split("/") or normalized_name.rsplit("/",1)[-1]!=normalized_name:
        raise ValueError("Uploaded filename must be a plain filename without directory components.")
    suffix=Path(normalized_name).suffix.lower()
    if suffix not in allowed:raise ValueError("Supported formats: PDF, DOCX, TXT, CSV, XLSX and PPTX.")
    if not content:raise ValueError("The uploaded document is empty.")
    if len(content)>settings.max_upload_mb*1024*1024:raise ValueError(f"Document exceeds {settings.max_upload_mb} MB.")
    if suffix==".pdf" and not content.startswith(b"%PDF-"):
        raise ValueError("The uploaded file does not have a valid PDF signature.")
    if suffix in {".docx",".xlsx",".pptx"}:
        if not content.startswith(b"PK\x03\x04"):
            raise ValueError("The Office document is not a valid ZIP-based file.")
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                infos=archive.infolist()
                if len(infos)>5000:raise ValueError("Office document contains too many archive entries.")
                total=sum(item.file_size for item in infos)
                if total>200*1024*1024:raise ValueError("Office document expands beyond the 200 MB safety limit.")
                if any(item.file_size/max(1,item.compress_size)>150 for item in infos):
                    raise ValueError("Office document compression ratio exceeds the safety limit.")
                from pathlib import PurePosixPath
                for info in infos:
                    normalized=info.filename.replace("\\","/")
                    archive_path=PurePosixPath(normalized)
                    unix_mode=(info.external_attr>>16)&0o170000
                    if (not archive_path.parts or normalized.startswith("/") or archive_path.is_absolute() or
                        ".." in archive_path.parts or ":" in archive_path.parts[0] or
                        unix_mode==0o120000 or info.flag_bits&0x1):
                        raise ValueError("Office document contains an unsafe, symbolic-link or encrypted archive entry.")
                required={"docx":"word/document.xml","xlsx":"xl/workbook.xml","pptx":"ppt/presentation.xml"}[suffix[1:]]
                if required not in archive.namelist() or "[Content_Types].xml" not in archive.namelist():
                    raise ValueError("Office document package structure is invalid.")
        except zipfile.BadZipFile as exc:
            raise ValueError("Office document archive is corrupted.") from exc
def _lease_heartbeat(db,doc_id,token,stop,lost):
    interval=max(5.0,(settings.processing_lock_minutes*60)/3.0)
    while not stop.wait(interval):
        try:
            if not db.refresh_ingestion_lock(doc_id,token):
                lost.set();return
        except Exception as exc:
            transient=isinstance(exc, __import__("sqlite3").OperationalError) and any(
                marker in str(exc).lower() for marker in ("busy","locked","temporarily unavailable"))
            if transient:
                renewed=False
                for attempt in range(3):
                    if stop.wait(min(1.0,0.2*(2**attempt))):return
                    try:
                        if db.refresh_ingestion_lock(doc_id,token):
                            renewed=True;break
                        lost.set();return
                    except Exception as retry_exc:
                        if not (isinstance(retry_exc,__import__("sqlite3").OperationalError) and
                                any(x in str(retry_exc).lower() for x in ("busy","locked","temporarily unavailable"))):
                            log.exception("Non-transient lease renewal failure for %s",doc_id);lost.set();return
                if renewed:continue
            log.exception("Could not renew ingestion lease for %s",doc_id)
            lost.set();return

@serialized_storage_operation
def ingest_document(filename:str,content:bytes,force=False,target_document_id=None)->dict:
    started=time.perf_counter()
    settings.ensure_directories();_validate_document_bytes(filename,content)
    digest=hashlib.sha256(content).hexdigest();db=get_db();existing=db.get_document(target_document_id) if target_document_id else db.get_document_by_hash(digest)
    if existing and existing.get("status")=="indexed" and not force:
        return {"status":"duplicate","document":existing,"message":f"Already indexed as {existing['filename']}."}
    doc_id=existing["document_id"] if existing else uuid.uuid4().hex
    safe_name=existing["filename"] if existing else Path(filename).name
    old_path=Path(existing["stored_path"]) if existing and existing.get("stored_path") else None
    token=uuid.uuid4().hex
    # Persist bytes to a durable, uniquely named path BEFORE recording/acquiring the lock.
    # For a new document this path is stored in SQLite, so restart recovery can retry it.
    staging_path=settings.upload_dir/f"{doc_id}_{token}_{safe_name}.staging"
    staging_path.write_bytes(content)
    acquired_id=db.acquire_ingestion_lock(doc_id,safe_name,digest,staging_path,token)
    if not acquired_id:
        staging_path.unlink(missing_ok=True)
        raise RuntimeError("This document is already being processed by another request. Try again shortly.")
    if acquired_id!=doc_id:
        doc_id=acquired_id
        row=db.get_document(doc_id)
        if row:safe_name=row["filename"]
        old_path=Path(row["stored_path"]) if row and row.get("stored_path") and Path(row["stored_path"]).exists() else None
        # Re-key the already-persisted upload before processing.
        new_staging=settings.upload_dir/f"{doc_id}_{token}_{safe_name}.staging"
        staging_path.replace(new_staging);staging_path=new_staging
        db.update_document(doc_id,pending_upload_path=str(staging_path))
    version=uuid.uuid4().hex
    final_path=settings.upload_dir/f"{doc_id}_{version}_{safe_name}"
    stop=threading.Event();lost=threading.Event()
    heartbeat=threading.Thread(target=_lease_heartbeat,args=(db,doc_id,token,stop,lost),daemon=True)
    heartbeat.start()
    try:
        from src.ingestion.document_loader import load_document
        from src.ingestion.chunker import split_pages
        pages=load_document(content,safe_name)
        if lost.is_set() or not db.refresh_ingestion_lock(doc_id,token):
            raise RuntimeError("The document processing lease expired or was acquired by another worker.")
        docs=split_pages(pages,document_id=doc_id)
        if not docs:raise ValueError("No text chunks were generated.")
        for d in docs:d.metadata["index_version"]=version
        ids=[hashlib.sha256(f"{doc_id}:{version}:{i}:{d.page_content}".encode()).hexdigest() for i,d in enumerate(docs)]
        for i,d in enumerate(docs):d.metadata["vector_id"]=ids[i]
        vectors=get_vector_store()
        vectors.add_documents(docs,ids)
        inserted=vectors.count_version(doc_id,version)
        if inserted!=len(docs):raise RuntimeError(f"Vector index verification failed: expected {len(docs)}, found {inserted}.")
        chunks=[{"chunk_id":ids[i],"page":d.metadata["page"],"content":d.page_content,
            "source_location":d.metadata.get("source_location",""),"sheet":d.metadata.get("sheet",""),
            "row_start":d.metadata.get("row_start"),"row_end":d.metadata.get("row_end")} for i,d in enumerate(docs)]
        db.replace_chunks(doc_id,safe_name,version,chunks)
        if lost.is_set() or not db.refresh_ingestion_lock(doc_id,token):
            raise RuntimeError("The document processing lease expired or was acquired by another worker.")
        staging_path.replace(final_path)
        with STORAGE_COORDINATION_LOCK:
            db.activate_document({"document_id":doc_id,"filename":safe_name,"sha256":digest,"stored_path":str(final_path),
                "page_count":max(p["page"] for p in pages),"chunk_count":len(docs),"index_version":version},token)
            try:vectors.activate_version(doc_id,version)
            except Exception as cleanup_exc:
                db.enqueue_cleanup(doc_id,"vector_old_versions",{"active_version":version})
                log.exception("New index is active, but old Chroma vectors could not be cleaned; cleanup queued.")
        try:db.delete_old_chunk_versions(doc_id,version)
        except Exception:log.exception("New index is active, but old keyword chunks could not be cleaned.")
        if old_path and old_path.exists() and old_path!=final_path:
            try:old_path.unlink()
            except OSError as cleanup_exc:
                db.enqueue_cleanup(doc_id,"source_file",{"path":str(old_path)})
                log.exception("Superseded source file cleanup queued: %s",old_path)
        elapsed=time.perf_counter()-started
        log.info("Indexed document %s: pages=%s chunks=%s seconds=%.3f",safe_name,max(p["page"] for p in pages),len(docs),elapsed)
        return {"status":"indexed","document":{"document_id":doc_id,"filename":safe_name,"page_count":max(p["page"] for p in pages),
            "chunk_count":len(docs),"index_version":version,"processing_seconds":elapsed},
            "message":f"Indexed {safe_name}: {max(p['page'] for p in pages)} pages, {len(docs)} chunks in {elapsed:.2f}s."}
    except Exception as exc:
        current=db.get_document(doc_id)
        active=(current or {}).get("index_version")==version and (current or {}).get("status")=="indexed"
        if not active:
            try:get_vector_store().delete_document_version(doc_id,version)
            except Exception:log.exception("Could not clean staged vector version %s",version)
            try:db.delete_chunk_version(doc_id,version)
            except Exception:log.exception("Could not clean staged keyword version %s",version)
            old_record=current or {}
            old_index_is_usable=bool(old_path and old_path.exists() and old_record.get("index_version") and old_record.get("chunk_count",0)>0)
            if old_index_is_usable:
                preserved_path=old_path
                staging_path.unlink(missing_ok=True)
                final_path.unlink(missing_ok=True)
            else:
                # If failure happened after the staging rename but before SQLite activation,
                # move the durable bytes back to the recoverable staging path.
                if final_path.exists() and not staging_path.exists():
                    final_path.replace(staging_path)
                preserved_path=staging_path
            failure_status="indexed" if old_index_is_usable else "failed"
            failure_message=("Re-index failed; the previous active index was retained. " if old_index_is_usable else "")+str(exc)
            updated=db.set_document_status(doc_id,safe_name,digest,preserved_path,failure_status,failure_message,token=token)
            if not updated:
                log.warning("Ingestion lease was lost for %s; another worker owns the document now.",safe_name)
        log.exception("Document ingestion failed for %s",safe_name)
        raise
    finally:
        stop.set();heartbeat.join(timeout=2)
def ingest_pdf(filename:str,content:bytes,force=False)->dict:
    if Path(filename).suffix.lower()!=".pdf":raise ValueError("Only PDF files are accepted by ingest_pdf.")
    return ingest_document(filename,content,force=force)
def reindex_document(document_id):
    record=get_db().get_document(document_id)
    if not record:raise ValueError("Document was not found.")
    pending=Path(record.get("pending_upload_path") or "")
    active=Path(record.get("stored_path") or "")
    path=pending if pending.is_file() else active
    if not path.exists():raise FileNotFoundError(f"Original document is missing: {path}")
    return ingest_document(record["filename"],path.read_bytes(),force=True,target_document_id=document_id)
@serialized_storage_operation
def recover_ingestion():
    db=get_db()
    recovered=db.recover_expired_ingestions()
    db.clear_expired_locks()
    deleted=recover_document_deletions()
    cleanup_jobs=retry_cleanup_jobs()
    cleanup_orphan_uploads()
    reconciliation=reconcile_storage()
    pending_jobs=db.list_cleanup_jobs()
    report={"ingestion":recovered,"deletions":deleted,"cleanup_jobs":cleanup_jobs,
            "pending_cleanup_count":len(pending_jobs),"pending_cleanup_jobs":pending_jobs,
            "storage":reconciliation}
    if pending_jobs:
        log.warning("Startup recovery left %d cleanup jobs pending.",len(pending_jobs))
    return report

def cleanup_orphan_uploads(grace_seconds=300):
    """Remove abandoned temp files, but never delete a file still referenced by SQLite."""
    settings.ensure_directories()
    referenced=set()
    for row in get_db().list_documents():
        for raw in (row.get("stored_path"),row.get("pending_upload_path")):
            if raw:referenced.add(str(Path(raw).resolve()))
    cutoff=time.time()-max(0,grace_seconds);removed=[]
    import re
    owned_upload=re.compile(r"^[a-f0-9]{32}_[a-f0-9]{32}_.+",re.I)
    for path in settings.upload_dir.iterdir():
        if not path.is_file() or path.name==".gitkeep":continue
        # Remove orphaned final files too: a crash can occur after staging->final
        # rename but before SQLite switches the active index pointer.
        if not (path.name.endswith((".staging",".uploading")) or owned_upload.match(path.name)):continue
        try:
            if path.stat().st_mtime>cutoff or str(path.resolve()) in referenced:continue
            path.unlink();removed.append(path.name)
        except OSError:log.exception("Could not remove orphan upload artifact %s",path)
    if removed:log.info("Removed %d orphan upload artifacts.",len(removed))
    return removed
def retry_failed_document(document_id):
    return reindex_document(document_id)
def _finish_document_deletion(record):
    """Idempotent cleanup; SQLite tombstone remains until every resource is removed."""
    doc_id=record["document_id"]
    get_vector_store().delete_document(doc_id)
    for raw in {record.get("stored_path",""),record.get("pending_upload_path","")}:
        if raw:
            path=Path(raw)
            try:path.unlink(missing_ok=True)
            except OSError as exc:
                get_db().enqueue_cleanup(doc_id,"source_file",{"path":str(path)})
                raise RuntimeError(f"Source-file cleanup is pending for {path.name}: {exc}") from exc
    # Only remove the SQLite tombstone after vector and file deletion succeeded.
    get_db().delete_document(doc_id)
    return True

@serialized_storage_operation
def delete_document(document_id):
    if not isinstance(document_id,str) or not __import__("re").fullmatch(r"[a-fA-F0-9]{32}",document_id):
        raise ValueError("Invalid document identifier.")
    db=get_db()
    with STORAGE_COORDINATION_LOCK:
        record=db.claim_document_deletion(document_id)
        if not record:return False
        try:return _finish_document_deletion(record)
        except Exception:
            log.exception("Document deletion for %s is incomplete; tombstone retained for recovery.",document_id)
            raise

def recover_document_deletions():
    db=get_db();recovered=[]
    for record in db.list_documents():
        if record.get("status")!="deleting":continue
        try:
            with STORAGE_COORDINATION_LOCK:_finish_document_deletion(record)
            recovered.append(record["document_id"])
        except Exception:log.exception("Could not finish deletion recovery for %s",record["document_id"])
    return recovered

def retry_cleanup_jobs():
    db=get_db();completed=[]
    for job in db.list_cleanup_jobs():
        import json
        try:
            payload=json.loads(job["payload_json"])
            if job["job_type"]=="source_file":Path(payload["path"]).unlink(missing_ok=True)
            elif job["job_type"]=="vector_version":get_vector_store().delete_document_version(job["document_id"],payload["version"])
            elif job["job_type"]=="vector_old_versions":get_vector_store().activate_version(job["document_id"],payload["active_version"])
            elif job["job_type"]=="vector_document":get_vector_store().delete_document(job["document_id"])
            else:raise ValueError(f"Unknown cleanup job type: {job['job_type']}")
            db.finish_cleanup_job(job["job_id"]);completed.append(job["job_id"])
        except Exception as exc:
            db.fail_cleanup_job(job["job_id"],exc);log.exception("Cleanup job %s will be retried.",job["job_id"])
    return completed

def reconcile_storage(db=None,vectors=None):
    """Reconcile Chroma vectors against SQLite's active document/version registry."""
    db=db or get_db();active=db.orphaned_vector_candidates();report={"orphan_vectors_removed":0,"stale_vectors_removed":0,
        "missing_active_vectors":[],"fts_integrity":db.check_fts_integrity()}
    try:
        vectors=vectors or get_vector_store();records=vectors.all_records();remove=[];counts={}
        for vector_id,metadata in records:
            doc_id=(metadata or {}).get("document_id");version=(metadata or {}).get("index_version")
            expected_record=active.get(doc_id)
            if expected_record is None:remove.append(vector_id);report["orphan_vectors_removed"]+=1
            elif expected_record["status"]=="processing":
                # A live worker may have staged a not-yet-committed vector version.
                # Retrieval still filters to SQLite's active version; defer cleanup.
                if version==expected_record["version"]:counts[(doc_id,version)]=counts.get((doc_id,version),0)+1
            elif not version or version!=expected_record["version"]:
                remove.append(vector_id);report["stale_vectors_removed"]+=1
            else:counts[(doc_id,version)]=counts.get((doc_id,version),0)+1
        vectors.delete_ids(remove)
        for doc_id,active_record in active.items():
            version=active_record["version"]
            record=db.get_document(doc_id)
            if record and version and record.get("chunk_count",0)>0 and counts.get((doc_id,version),0)==0:
                report["missing_active_vectors"].append({"document_id":doc_id,"version":version})
    except Exception as exc:
        report["vector_reconciliation_error"]=str(exc)[:1000];log.exception("Storage reconciliation failed")
    return report

@serialized_storage_operation
def backfill_keyword_index():
    """Populate SQLite FTS for documents indexed by the V2 baseline."""
    db=get_db();updated=[]
    from src.ingestion.document_loader import load_document
    from src.ingestion.chunker import split_pages
    for record in db.list_documents():
        if record.get("status")!="indexed":continue
        with db.connect() as con:
            count=con.execute("SELECT COUNT(*) FROM document_chunks WHERE document_id=?",(record["document_id"],)).fetchone()[0]
        if count or not Path(record["stored_path"]).exists():continue
        try:
            raw=Path(record["stored_path"]).read_bytes()
            pages=load_document(raw,record["filename"])
            chunks=split_pages(pages,record["document_id"])
            version=record.get("index_version") or "legacy"
            entries=[]
            for i,d in enumerate(chunks):
                cid=hashlib.sha256(f"legacy:{record['document_id']}:{i}:{d.page_content}".encode()).hexdigest()
                entries.append({"chunk_id":cid,"page":d.metadata["page"],"content":d.page_content})
            db.replace_chunks(record["document_id"],record["filename"],version,entries)
            db.update_document(record["document_id"],index_version=version)
            updated.append(record["document_id"])
        except Exception:
            log.exception("Could not backfill keyword index for %s",record["filename"])
    return updated
