"""Coordinated, validated and rollback-capable application backup helpers."""
from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import json, os, shutil, sqlite3, uuid, hashlib, logging
from src.config import settings
from src.database.storage_lock import serialized_storage_operation

log=logging.getLogger(__name__)

def _stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

def _sqlite_integrity(path:Path):
    if not path.is_file():raise RuntimeError(f"SQLite database is missing: {path}")
    con=sqlite3.connect(f"file:{path.resolve()}?mode=ro",uri=True)
    try:
        result=con.execute("PRAGMA integrity_check").fetchone()
        if not result or result[0]!="ok":raise RuntimeError(f"SQLite integrity check failed for {path}: {result}")
    finally:con.close()

def _validate_chroma_directory(path:Path):
    if not path.is_dir():raise RuntimeError(f"ChromaDB snapshot directory is missing: {path}")
    db=path/"chroma.sqlite3"
    if not db.is_file():raise RuntimeError("ChromaDB snapshot does not contain chroma.sqlite3.")
    _sqlite_integrity(db)

def _validate_sqlite_application(path:Path):
    _sqlite_integrity(path)
    con=sqlite3.connect(path)
    try:
        tables={row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "documents" not in tables:raise RuntimeError("SQLite backup is missing the documents table.")
        columns={row[1] for row in con.execute("PRAGMA table_info(documents)")}
        required={"document_id","stored_path","pending_upload_path","status","index_version","sha256"}
        if not required.issubset(columns):raise RuntimeError(f"SQLite documents schema is incomplete: {sorted(required-columns)}")
        if "document_chunks" not in tables:raise RuntimeError("SQLite backup is missing document_chunks.")
        if "document_chunks_fts" not in tables:raise RuntimeError("SQLite backup is missing the FTS5 index.")
        con.execute("INSERT INTO document_chunks_fts(document_chunks_fts) VALUES('integrity-check')")
        fts_count=con.execute("SELECT COUNT(*) FROM document_chunks_fts").fetchone()[0]
        chunk_count=con.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
        if fts_count!=chunk_count:
            raise RuntimeError(f"FTS5 row count mismatch: {fts_count} FTS rows vs {chunk_count} chunks.")
        mismatches=con.execute("""SELECT d.document_id,d.index_version,COUNT(c.chunk_id)
            FROM documents d LEFT JOIN document_chunks c ON c.document_id=d.document_id
            AND c.version=d.index_version
            WHERE d.status='indexed' AND d.index_version<>'' GROUP BY d.document_id,d.index_version
            HAVING COUNT(c.chunk_id)<>d.chunk_count""").fetchall()
        if mismatches:raise RuntimeError(f"Active SQLite chunk versions are inconsistent: {mismatches[:5]}")
        return {"fts_rows":fts_count,"chunk_rows":chunk_count,"active_documents":con.execute(
            "SELECT COUNT(*) FROM documents WHERE status='indexed'").fetchone()[0]}
    finally:con.close()

def _open_chroma_collection(chroma_path:Path):
    try:
        import chromadb
        client=chromadb.PersistentClient(path=str(chroma_path))
        return client.get_collection("documind_documents")
    except Exception as exc:
        raise RuntimeError(f"Could not open ChromaDB snapshot for validation: {type(exc).__name__}: {exc}") from exc

def _active_documents_from_sqlite(sqlite_path:Path):
    con=sqlite3.connect(sqlite_path);con.row_factory=sqlite3.Row
    try:
        return [dict(row) for row in con.execute(
            "SELECT document_id,status,index_version,chunk_count FROM documents")]
    finally:con.close()

def _validate_chroma_versions(sqlite_path:Path,chroma_path:Path):
    """Compare active SQLite index versions to Chroma metadata without loading embeddings."""
    collection=_open_chroma_collection(chroma_path)
    result=collection.get(include=["metadatas"])
    records=list(zip(result.get("ids",[]),result.get("metadatas",[])))
    counts={}
    for _,metadata in records:
        metadata=metadata or {};key=(metadata.get("document_id"),metadata.get("index_version"))
        counts[key]=counts.get(key,0)+1
    rows=_active_documents_from_sqlite(sqlite_path);missing=[]
    for row in rows:
        if row.get("status")=="indexed" and row.get("index_version") and row.get("chunk_count",0)>0:
            count=counts.get((row["document_id"],row["index_version"]),0)
            if count!=row["chunk_count"]:
                missing.append({"document_id":row["document_id"],"version":row["index_version"],
                    "expected":row["chunk_count"],"found":count})
    if missing:raise RuntimeError(f"Chroma active index versions do not match SQLite: {missing[:5]}")
    return {"vector_records":len(records),"active_versions_checked":len([
        row for row in rows if row.get("status")=="indexed" and row.get("index_version")])}

def _reconcile_restored_storage(sqlite_path:Path,chroma_path:Path):
    """Run deterministic SQLite/FTS and Chroma version reconciliation after restore."""
    collection=_open_chroma_collection(chroma_path)
    active={row["document_id"]:row for row in _active_documents_from_sqlite(sqlite_path)
        if row["status"]=="processing" or (row["status"]=="indexed" and row["index_version"])}
    result=collection.get(include=["metadatas"]);ids=result.get("ids",[]);metas=result.get("metadatas",[])
    remove=[];counts={}
    for vector_id,metadata in zip(ids,metas):
        metadata=metadata or {};doc_id=metadata.get("document_id");version=metadata.get("index_version")
        expected=active.get(doc_id)
        if expected is None:remove.append(vector_id)
        elif expected.get("status")=="processing":
            if version==expected.get("index_version"):counts[(doc_id,version)]=counts.get((doc_id,version),0)+1
        elif not version or version!=expected.get("index_version"):remove.append(vector_id)
        else:counts[(doc_id,version)]=counts.get((doc_id,version),0)+1
    if remove:collection.delete(ids=remove)
    missing=[]
    for row in active.values():
        version=row.get("index_version")
        if row.get("status")=="indexed" and version and row.get("chunk_count",0)>0:
            if counts.get((row["document_id"],version),0)!=row["chunk_count"]:
                missing.append({"document_id":row["document_id"],"version":version,
                    "expected":row["chunk_count"],"found":counts.get((row["document_id"],version),0)})
    con=sqlite3.connect(sqlite_path)
    try:
        con.execute("INSERT INTO document_chunks_fts(document_chunks_fts) VALUES('integrity-check')")
        fts_count=con.execute("SELECT COUNT(*) FROM document_chunks_fts").fetchone()[0]
        chunk_count=con.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
        fts={"ok":fts_count==chunk_count,"fts_rows":fts_count,"chunk_rows":chunk_count}
    except sqlite3.OperationalError as exc:fts={"ok":False,"reason":str(exc)}
    finally:con.close()
    return {"orphan_vectors_removed":len(remove),"missing_active_vectors":missing,"fts_integrity":fts}


def _backup_database_unlocked(destination=None):
    stamp=_stamp()
    target=Path(destination or (settings.project_root/"data"/"backups"/f"documind-{stamp}.sqlite3"))
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_name(target.name+f".{uuid.uuid4().hex}.partial")
    source=sqlite3.connect(settings.sqlite_path);backup=sqlite3.connect(temp)
    try:
        source.backup(backup)
        result=backup.execute("PRAGMA integrity_check").fetchone()
        if not result or result[0]!="ok":raise RuntimeError(f"Backup integrity check failed: {result}")
        backup.commit()
    except Exception:
        backup.close();source.close();temp.unlink(missing_ok=True);raise
    else:backup.close();source.close()
    os.replace(temp,target)
    return target

@serialized_storage_operation
def backup_database(destination=None):
    """Create a consistent standalone SQLite snapshot under the shared storage lock."""
    return _backup_database_unlocked(destination)

@serialized_storage_operation
def backup_application(destination=None):
    """Create a coordinated, fully validated SQLite, Chroma and upload snapshot.

    A failed attempt writes a separate failure manifest and never removes a prior
    successful backup at the requested destination.
    """
    stamp=_stamp()
    folder=Path(destination or (settings.project_root/"data"/"backups"/f"application-{stamp}"))
    folder.parent.mkdir(parents=True,exist_ok=True)
    token=uuid.uuid4().hex
    temp=folder.with_name(folder.name+f".{token}.partial")
    previous=folder.with_name(folder.name+f".{token}.previous")
    temp.mkdir(parents=True)
    manifest={"created_at":datetime.now(timezone.utc).isoformat(),"status":"in_progress",
        "sqlite_file":"documind.sqlite3","chroma_directory":"chroma_db",
        "uploads_directory":"uploads","source_files":[]}
    try:
        from src.services import get_vector_store,get_db,STORAGE_COORDINATION_LOCK
        upload_backup=temp/"uploads";upload_backup.mkdir()
        source_files=[]
        with STORAGE_COORDINATION_LOCK:
            sqlite_path=_backup_database_unlocked(temp/"documind.sqlite3")
            chroma_path=get_vector_store().snapshot(temp/"chroma_db")
            for record in get_db().list_documents():
                for column in ("stored_path","pending_upload_path"):
                    raw=record.get(column)
                    if not raw:continue
                    source=Path(raw)
                    if not source.is_file():
                        raise RuntimeError(f"Cannot create a consistent backup: referenced source file is missing: {source}")
                    backup_name=f"{record['document_id']}_{column}_{source.name}"
                    destination_file=upload_backup/backup_name
                    if destination_file.exists():
                        raise RuntimeError(f"Duplicate backup upload destination: {backup_name}")
                    shutil.copy2(source,destination_file)
                    digest=hashlib.sha256(destination_file.read_bytes()).hexdigest()
                    source_files.append({"document_id":record["document_id"],"column":column,
                        "original_path":str(source),"backup_path":"uploads/"+backup_name,"sha256":digest})
        sqlite_report=_validate_sqlite_application(sqlite_path)
        _validate_chroma_directory(chroma_path)
        vector_report=_validate_chroma_versions(sqlite_path,chroma_path)
        manifest.update({"status":"success","completed_at":datetime.now(timezone.utc).isoformat(),
            "source_files":source_files,"sqlite_integrity":"ok","chroma_integrity":"ok",
            "sqlite_validation":sqlite_report,"chroma_validation":vector_report,
            "note":"Stop all writers for a consistent multi-process backup."})
        (temp/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        # Swap only after every component and the manifest have passed validation.
        if folder.exists():folder.replace(previous)
        try:
            temp.replace(folder)
        except Exception:
            if previous.exists() and not folder.exists():previous.replace(folder)
            raise
        if previous.exists():shutil.rmtree(previous,ignore_errors=True)
        return {"directory":folder,"sqlite":folder/"documind.sqlite3",
            "chroma":folder/"chroma_db","manifest":folder/"manifest.json"}
    except Exception as exc:
        log.exception("Application backup failed; existing valid backup was preserved.")
        manifest.update({"status":"failed","failed_at":datetime.now(timezone.utc).isoformat(),
            "failure_reason":f"{type(exc).__name__}: {exc}"})
        failure_manifest=folder.with_name(folder.name+f".failed-{stamp}-{token[:8]}.manifest.json")
        try:
            failure_manifest.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        except Exception:
            log.exception("Could not persist application backup failure manifest: %s",failure_manifest)
        shutil.rmtree(temp,ignore_errors=True)
        if previous.exists() and not folder.exists():
            previous.replace(folder)
        raise

def backup_if_due(max_age_seconds=86400,retention_count=14):
    folder=settings.project_root/"data"/"backups";folder.mkdir(parents=True,exist_ok=True)
    candidates=sorted((p for p in folder.glob("application-*") if p.is_dir()),
        key=lambda p:p.stat().st_mtime,reverse=True)
    if candidates and datetime.now(timezone.utc).timestamp()-candidates[0].stat().st_mtime<max_age_seconds:return None
    created=backup_application()
    all_backups=sorted((p for p in folder.glob("application-*") if p.is_dir()),
        key=lambda p:p.stat().st_mtime,reverse=True)
    for obsolete in all_backups[max(1,retention_count):]:shutil.rmtree(obsolete,ignore_errors=True)
    return created

@serialized_storage_operation
def restore_database(backup_path):
    """Restore one SQLite file atomically, retaining rollback copies until verified.

    Stop the application and all workers before invoking this helper.
    """
    source=Path(backup_path);_sqlite_integrity(source)
    target=Path(settings.sqlite_path);target.parent.mkdir(parents=True,exist_ok=True)
    token=uuid.uuid4().hex;staged=target.with_name(target.name+f".{token}.restore")
    rollback=target.with_name(target.name+f".{token}.rollback")
    sidecars=[Path(str(target)+"-wal"),Path(str(target)+"-shm")]
    sidecar_backups={item:item.with_name(item.name+f".{token}.rollback") for item in sidecars}
    src=sqlite3.connect(f"file:{source.resolve()}?mode=ro",uri=True);dst=sqlite3.connect(staged)
    try:src.backup(dst);dst.commit()
    finally:dst.close();src.close()
    _sqlite_integrity(staged)
    had_target=target.exists();moved_sidecars=[]
    try:
        if had_target:shutil.copy2(target,rollback)
        for sidecar in sidecars:
            if sidecar.exists():
                os.replace(sidecar,sidecar_backups[sidecar]);moved_sidecars.append(sidecar)
        os.replace(staged,target)
        _sqlite_integrity(target)
    except Exception:
        if rollback.exists():os.replace(rollback,target)
        for sidecar in moved_sidecars:
            saved=sidecar_backups[sidecar]
            if saved.exists():os.replace(saved,sidecar)
        raise
    finally:
        staged.unlink(missing_ok=True)
    rollback.unlink(missing_ok=True)
    for saved in sidecar_backups.values():saved.unlink(missing_ok=True)
    return target

def validate_application_backup(directory):
    folder=Path(directory).resolve()
    manifest_path=folder/"manifest.json"
    if not manifest_path.is_file():raise RuntimeError("Application backup manifest is missing.")
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") not in (None,"success"):
        raise RuntimeError(f"Backup manifest is not successful: {manifest.get('status')}")
    sqlite_path=(folder/manifest["sqlite_file"]).resolve()
    chroma_path=(folder/manifest["chroma_directory"]).resolve()
    if not sqlite_path.is_relative_to(folder) or not chroma_path.is_relative_to(folder):
        raise RuntimeError("Backup manifest contains an unsafe path.")
    sqlite_report=_validate_sqlite_application(sqlite_path)
    _validate_chroma_directory(chroma_path)
    chroma_report=_validate_chroma_versions(sqlite_path,chroma_path)
    upload_dir=(folder/manifest.get("uploads_directory","uploads")).resolve()
    if not upload_dir.is_relative_to(folder) or not upload_dir.is_dir():
        raise RuntimeError("Application backup upload directory is missing or unsafe.")
    manifest_map={}
    for item in manifest.get("source_files",[]):
        key=(item.get("document_id"),item.get("column"))
        if item.get("column") not in {"stored_path","pending_upload_path"}:
            raise RuntimeError("Application backup contains an invalid source-path field.")
        if key in manifest_map:raise RuntimeError(f"Duplicate source-file manifest entry: {key}")
        backup_file=(folder/item["backup_path"]).resolve()
        if not backup_file.is_relative_to(upload_dir) or not backup_file.is_file():
            raise RuntimeError(f"Application backup is missing or has an unsafe source file: {item.get('backup_path')}")
        if not item.get("document_id") or not Path(item.get("original_path","")).name:
            raise RuntimeError("Application backup contains incomplete source-file metadata.")
        if item.get("backup_path") in {v.get("backup_path") for v in manifest_map.values()}:
            raise RuntimeError("Multiple SQLite paths map to the same backup upload file.")
        digest=hashlib.sha256(backup_file.read_bytes()).hexdigest()
        if item.get("sha256") and digest!=item["sha256"]:
            raise RuntimeError(f"Uploaded source-file hash mismatch: {item.get('backup_path')}")
        manifest_map[key]=item
    con=sqlite3.connect(sqlite_path);con.row_factory=sqlite3.Row
    try:
        rows=con.execute("SELECT document_id,stored_path,pending_upload_path,status,sha256 FROM documents").fetchall()
        for row in rows:
            for column in ("stored_path","pending_upload_path"):
                raw=row[column]
                key=(row["document_id"],column)
                if raw and key not in manifest_map:
                    raise RuntimeError(f"SQLite path has no manifest entry: {row['document_id']} / {column}.")
                if not raw and key in manifest_map:
                    raise RuntimeError(f"Manifest contains a source path absent from SQLite: {row['document_id']} / {column}.")
                if raw and str(Path(manifest_map[key]["original_path"]))!=str(Path(raw)):
                    raise RuntimeError(f"Manifest original path does not match SQLite for {row['document_id']} / {column}.")
        if len(manifest_map)!=sum(bool(row[column]) for row in rows for column in ("stored_path","pending_upload_path")):
            raise RuntimeError("Backup manifest source-file count does not match SQLite path references.")
    finally:con.close()
    return {"valid":True,"manifest":manifest,"sqlite_validation":sqlite_report,
            "chroma_validation":chroma_report,"source_file_count":len(manifest_map)}

def _remove_path(path:Path):
    if path.is_dir():shutil.rmtree(path,ignore_errors=True)
    else:path.unlink(missing_ok=True)

@serialized_storage_operation
def recover_interrupted_restores(directory=None):
    """Roll back any full restore interrupted before its commit journal was removed."""
    root=Path(directory or settings.sqlite_path.parent).resolve()
    recovered=[]
    if not root.exists():return recovered
    for journal in root.glob(".documind-restore-*.json"):
        try:
            payload=json.loads(journal.read_text(encoding="utf-8"))
            for item in reversed(payload.get("targets",[])):
                target=Path(item["target"]);rollback=Path(item["rollback"])
                if item.get("had_target") and rollback.exists():
                    _remove_path(target);os.replace(rollback,target)
                elif not item.get("had_target"):
                    _remove_path(target)
            for item in payload.get("sidecars",[]):
                sidecar=Path(item["target"]);rollback=Path(item["rollback"])
                if item.get("had_target") and rollback.exists():
                    sidecar.unlink(missing_ok=True);os.replace(rollback,sidecar)
                elif not item.get("had_target"):
                    sidecar.unlink(missing_ok=True)
            for raw in payload.get("stages",[]):_remove_path(Path(raw))
            journal.unlink(missing_ok=True);recovered.append(journal.name)
        except Exception:
            # Leave the journal in place so the next startup can retry recovery.
            continue
    return recovered

def _write_restore_journal(path:Path,payload:dict):
    temp=path.with_suffix(path.suffix+".partial")
    temp.write_text(json.dumps(payload,indent=2),encoding="utf-8")
    os.replace(temp,path)

@serialized_storage_operation
def restore_application_backup(directory,application_stopped=False):
    """Restore SQLite, Chroma and uploads as one rollback-capable operation."""
    if not application_stopped:
        raise RuntimeError("Stop the application and all worker processes before restoring a full backup.")
    checked=validate_application_backup(directory);folder=Path(directory).resolve();manifest=checked["manifest"]
    target_chroma=Path(settings.chroma_dir);target_uploads=Path(settings.upload_dir);target_db=Path(settings.sqlite_path)
    for target in (target_chroma,target_uploads,target_db):target.parent.mkdir(parents=True,exist_ok=True)
    token=uuid.uuid4().hex
    staged_chroma=target_chroma.with_name(target_chroma.name+f".{token}.stage")
    staged_uploads=target_uploads.with_name(target_uploads.name+f".{token}.stage")
    staged_db=target_db.with_name(target_db.name+f".{token}.stage")
    targets=[(target_chroma,staged_chroma),(target_uploads,staged_uploads),(target_db,staged_db)]
    rollback={target:target.with_name(target.name+f".{token}.rollback") for target,_ in targets}
    installed=[]
    sidecars=[Path(str(target_db)+"-wal"),Path(str(target_db)+"-shm")]
    sidecar_rollbacks={item:item.with_name(item.name+f".{token}.rollback") for item in sidecars}
    moved_sidecars=[]
    journal=target_db.parent/f".documind-restore-{token}.json"
    journal_payload={"targets":[{"target":str(target),"rollback":str(rollback[target]),
        "had_target":target.exists()} for target,_ in targets],
        "sidecars":[{"target":str(item),"rollback":str(sidecar_rollbacks[item]),
        "had_target":item.exists()} for item in sidecars],
        "stages":[str(stage) for _,stage in targets]}
    try:
        _write_restore_journal(journal,journal_payload)
        shutil.copytree(folder/manifest["chroma_directory"],staged_chroma)
        _validate_chroma_directory(staged_chroma)
        staged_uploads.mkdir(parents=True)
        path_map={}
        for item in manifest.get("source_files",[]):
            original=Path(item["original_path"])
            # Include document ID and path role to avoid collisions for duplicate basenames.
            unique=f"{item['document_id']}_{item['column']}_{original.name}"
            shutil.copy2(folder/item["backup_path"],staged_uploads/unique)
            path_map[(item["document_id"],item["column"])]=str(target_uploads/unique)
        src=sqlite3.connect(f"file:{(folder/manifest['sqlite_file']).resolve()}?mode=ro",uri=True)
        dst=sqlite3.connect(staged_db)
        try:
            src.backup(dst)
            columns={row[1] for row in dst.execute("PRAGMA table_info(documents)")}
            for (doc_id,column),new_path in path_map.items():
                if column not in columns:raise RuntimeError(f"Database is missing expected column {column}.")
                dst.execute(f"UPDATE documents SET {column}=? WHERE document_id=?",(new_path,doc_id))
            dst.commit()
            integrity=dst.execute("PRAGMA integrity_check").fetchone()
            if not integrity or integrity[0]!="ok":raise RuntimeError("Staged restored database failed integrity_check.")
        finally:dst.close();src.close()
        # Preserve SQLite WAL sidecars too; stale WAL content must never be replayed
        # against the restored database.
        for sidecar in sidecars:
            if sidecar.exists():
                os.replace(sidecar,sidecar_rollbacks[sidecar]);moved_sidecars.append(sidecar)
        # Preserve current targets, then install staged versions. Any failure rolls all
        # installed paths back to their previous versions.
        for target,stage in targets:
            if target.exists():os.replace(target,rollback[target])
            os.replace(stage,target)
            installed.append(target)
        _validate_sqlite_application(target_db)
        _validate_chroma_directory(target_chroma)
        _validate_chroma_versions(target_db,target_chroma)
        restored_db=sqlite3.connect(target_db);restored_db.row_factory=sqlite3.Row
        try:
            for item in manifest.get("source_files",[]):
                row=restored_db.execute(f"SELECT {item['column']} FROM documents WHERE document_id=?",
                    (item["document_id"],)).fetchone()
                expected=path_map[(item["document_id"],item["column"])]
                if row is None or row[item["column"]]!=expected or not Path(expected).is_file():
                    raise RuntimeError(f"Restored SQLite source-file mapping is invalid for {item['document_id']} / {item['column']}.")
        finally:restored_db.close()
        reconciliation=_reconcile_restored_storage(target_db,target_chroma)
        if reconciliation.get("missing_active_vectors"):
            raise RuntimeError(f"Storage reconciliation found missing active vectors: {reconciliation['missing_active_vectors'][:5]}")
        if not reconciliation.get("fts_integrity",{}).get("ok"):
            raise RuntimeError(f"FTS5 consistency check failed after restore: {reconciliation.get('fts_integrity')}")
        # Removing the journal commits the restore. Rollback files are only garbage
        # collected after this point, so a crash before commit can always be recovered.
        journal.unlink(missing_ok=True)
    except Exception:
        for target,_ in reversed(targets):
            if target in installed and target.exists():
                if target.is_dir():shutil.rmtree(target,ignore_errors=True)
                else:target.unlink(missing_ok=True)
            saved=rollback[target]
            if saved.exists():os.replace(saved,target)
        for sidecar in moved_sidecars:
            saved=sidecar_rollbacks[sidecar]
            if saved.exists():os.replace(saved,sidecar)
        journal.unlink(missing_ok=True)
        raise
    finally:
        for _,stage in targets:
            if stage.is_dir():shutil.rmtree(stage,ignore_errors=True)
            else:stage.unlink(missing_ok=True)
    for saved in rollback.values():
        if saved.is_dir():shutil.rmtree(saved,ignore_errors=True)
        else:saved.unlink(missing_ok=True)
    for saved in sidecar_rollbacks.values():saved.unlink(missing_ok=True)
    return {"sqlite":target_db,"chroma":target_chroma,"uploads":target_uploads,
        "restored":True,"reconciliation":reconciliation}
