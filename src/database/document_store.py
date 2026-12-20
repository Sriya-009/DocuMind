"""SQLite repository: transactional ingestion locks, FTS5 keyword index and conversation persistence."""
from __future__ import annotations
import json, sqlite3, re
from datetime import datetime, timezone, timedelta
from pathlib import Path
from src.config import settings
def now():return datetime.now(timezone.utc).isoformat()
class DocumentStore:
    def __init__(self,db_path=None):
        self.path=Path(db_path or settings.sqlite_path);self.path.parent.mkdir(parents=True,exist_ok=True);self.initialize()
    def connect(self):
        c=sqlite3.connect(self.path,timeout=30,isolation_level=None);c.row_factory=sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON");c.execute("PRAGMA busy_timeout=30000")
        return c
    def initialize(self):
        with self.connect() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript("""
            CREATE TABLE IF NOT EXISTS documents(
              document_id TEXT PRIMARY KEY,filename TEXT NOT NULL,sha256 TEXT UNIQUE NOT NULL,stored_path TEXT NOT NULL,
              page_count INTEGER NOT NULL DEFAULT 0,chunk_count INTEGER NOT NULL DEFAULT 0,status TEXT NOT NULL DEFAULT 'indexed',
              error TEXT NOT NULL DEFAULT '',index_version TEXT NOT NULL DEFAULT '',lock_token TEXT NOT NULL DEFAULT '',
              lock_expires_at TEXT NOT NULL DEFAULT '',created_at TEXT NOT NULL,updated_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS conversations(
              conversation_id TEXT PRIMARY KEY,title TEXT NOT NULL,document_ids_json TEXT NOT NULL DEFAULT '[]',
              summary TEXT NOT NULL DEFAULT '',created_at TEXT NOT NULL,updated_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS messages(
              id INTEGER PRIMARY KEY AUTOINCREMENT,conversation_id TEXT NOT NULL,role TEXT NOT NULL,content TEXT NOT NULL,
              sources_json TEXT NOT NULL DEFAULT '[]',created_at TEXT NOT NULL,
              FOREIGN KEY(conversation_id) REFERENCES conversations(conversation_id) ON DELETE CASCADE);
            CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id,id);
            CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);
            CREATE TABLE IF NOT EXISTS document_chunks(
              chunk_id TEXT PRIMARY KEY,document_id TEXT NOT NULL,filename TEXT NOT NULL,page INTEGER NOT NULL,
              content TEXT NOT NULL,version TEXT NOT NULL,created_at TEXT NOT NULL,
              source_location TEXT NOT NULL DEFAULT '',sheet TEXT NOT NULL DEFAULT '',
              row_start INTEGER,row_end INTEGER);
            CREATE INDEX IF NOT EXISTS idx_chunks_document ON document_chunks(document_id);
            CREATE TABLE IF NOT EXISTS cleanup_jobs(
              job_id TEXT PRIMARY KEY,document_id TEXT NOT NULL,job_type TEXT NOT NULL,payload_json TEXT NOT NULL,
              attempts INTEGER NOT NULL DEFAULT 0,last_error TEXT NOT NULL DEFAULT '',created_at TEXT NOT NULL,
              UNIQUE(document_id,job_type,payload_json));
            """)
            self._add(c,"document_chunks","source_location","TEXT NOT NULL DEFAULT ''")
            self._add(c,"document_chunks","sheet","TEXT NOT NULL DEFAULT ''")
            self._add(c,"document_chunks","row_start","INTEGER")
            self._add(c,"document_chunks","row_end","INTEGER")
            self._add(c,"documents","index_version","TEXT NOT NULL DEFAULT ''")
            self._add(c,"documents","lock_token","TEXT NOT NULL DEFAULT ''")
            self._add(c,"documents","lock_expires_at","TEXT NOT NULL DEFAULT ''")
            self._add(c,"documents","pending_upload_path","TEXT NOT NULL DEFAULT ''")
            self._add(c,"documents","pre_ingestion_status","TEXT NOT NULL DEFAULT ''")
            self._add(c,"documents","pre_ingestion_path","TEXT NOT NULL DEFAULT ''")
            self._add(c,"conversations","document_ids_json","TEXT NOT NULL DEFAULT '[]'")
            self._add(c,"conversations","summary","TEXT NOT NULL DEFAULT ''")
            try:c.execute("CREATE VIRTUAL TABLE IF NOT EXISTS document_chunks_fts USING fts5(chunk_id UNINDEXED,document_id UNINDEXED,filename UNINDEXED,page UNINDEXED,content,tokenize='unicode61')")
            except sqlite3.OperationalError:self.fts_available=False
            else:self.fts_available=True
    @staticmethod
    def _add(c,table,name,decl):
        cols={r["name"] for r in c.execute(f"PRAGMA table_info({table})")}
        if name not in cols:c.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
    def acquire_ingestion_lock(self,doc_id,filename,digest,path,token,lease_minutes=None):
        stamp=now();expires=(datetime.now(timezone.utc)+timedelta(minutes=lease_minutes or settings.processing_lock_minutes)).isoformat()
        c=self.connect()
        try:
            c.execute("BEGIN IMMEDIATE")
            row=c.execute("SELECT * FROM documents WHERE document_id=? OR sha256=?",(doc_id,digest)).fetchone()
            if row:
                if row["status"]=="deleting":
                    c.execute("ROLLBACK");return False
                if row["status"]=="processing" and row["lock_expires_at"] and row["lock_expires_at"]>stamp:
                    c.execute("ROLLBACK");return False
                doc_id=row["document_id"]
                c.execute("""UPDATE documents SET pre_ingestion_status=status,pre_ingestion_path=stored_path,
                    pending_upload_path=?,status='processing',error='',lock_token=?,lock_expires_at=?,updated_at=?
                    WHERE document_id=?""",(str(path),token,expires,stamp,doc_id))
            else:
                c.execute("""INSERT INTO documents(document_id,filename,sha256,stored_path,pending_upload_path,status,lock_token,lock_expires_at,created_at,updated_at)
                    VALUES(?,?,?,?,?, 'processing',?,?,?,?)""",(doc_id,filename,digest,str(path),str(path),token,expires,stamp,stamp))
            c.execute("COMMIT");return doc_id
        except Exception:
            try:c.execute("ROLLBACK")
            except Exception:pass
            raise
        finally:c.close()
    def refresh_ingestion_lock(self,doc_id,token,lease_minutes=None):
        stamp=now();expires=(datetime.now(timezone.utc)+timedelta(minutes=lease_minutes or settings.processing_lock_minutes)).isoformat()
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            cur=c.execute("UPDATE documents SET lock_expires_at=?,updated_at=? WHERE document_id=? AND status='processing' AND lock_token=?",
                          (expires,stamp,doc_id,token))
            c.execute("COMMIT")
            return cur.rowcount==1
    def activate_document(self,data,token):
        stamp=now()
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            cur=c.execute("""UPDATE documents SET filename=?,sha256=?,stored_path=?,page_count=?,chunk_count=?,
                status='indexed',error='',index_version=?,pending_upload_path='',pre_ingestion_status='',pre_ingestion_path='',lock_token='',lock_expires_at='',updated_at=?
                WHERE document_id=? AND status='processing' AND lock_token=?""",
                (data["filename"],data["sha256"],data["stored_path"],data["page_count"],data["chunk_count"],
                 data["index_version"],stamp,data["document_id"],token))
            if cur.rowcount!=1:
                c.execute("ROLLBACK")
                raise RuntimeError("Ingestion lock was lost before the new document index could be activated.")
            c.execute("COMMIT")
    def set_document_status(self,doc_id,filename,digest,path,status,error="",token=None,index_version=None,page_count=None,chunk_count=None):
        stamp=now();fields=["filename=?","stored_path=?","status=?","error=?","updated_at=?"];vals=[filename,str(path),status,error,stamp]
        if status!="processing":fields += ["lock_token=''","lock_expires_at=''","pre_ingestion_status=''","pre_ingestion_path=''"]
        if index_version is not None:fields.append("index_version=?");vals.append(index_version)
        if page_count is not None:fields.append("page_count=?");vals.append(page_count)
        if chunk_count is not None:fields.append("chunk_count=?");vals.append(chunk_count)
        where="WHERE document_id=?";where_values=[doc_id]
        if token is not None:
            where+=" AND status='processing' AND lock_token=?";where_values.append(token)
        with self.connect() as c:
            c.execute("INSERT OR IGNORE INTO documents(document_id,filename,sha256,stored_path,status,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
                      (doc_id,filename,digest,str(path),status,stamp,stamp))
            cur=c.execute("UPDATE documents SET "+",".join(fields)+" "+where,(*vals,*where_values))
            return cur.rowcount==1
    def recover_expired_ingestions(self):
        """Atomically mark only expired processing leases as failed and clear ownership."""
        stamp=now()
        message="Interrupted during a previous run. The preserved source file is available for retry."
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            rows=c.execute("""SELECT * FROM documents WHERE status IN ('pending','processing')
                AND (lock_expires_at='' OR lock_expires_at<=?)""",(stamp,)).fetchall()
            if rows:
                for row in rows:
                    active_path=row["pre_ingestion_path"] or row["stored_path"]
                    has_active=bool(row["pre_ingestion_status"]=="indexed" and row["index_version"] and
                                     int(row["chunk_count"] or 0)>0 and active_path and Path(active_path).exists())
                    restore="indexed" if has_active else "failed"
                    # Keep the pending upload path for an explicit retry; never replace the active path.
                    c.execute("""UPDATE documents SET status=?,error=?,stored_path=CASE WHEN ?='indexed' THEN ? ELSE stored_path END,
                        lock_token='',lock_expires_at='',pre_ingestion_status='',pre_ingestion_path='',updated_at=? WHERE document_id=? AND status IN ('pending','processing')
                        AND (lock_expires_at='' OR lock_expires_at<=?)""",
                        (restore,message if restore=="failed" else "Interrupted re-indexing. Previous active index preserved; pending upload is available for retry.",
                         restore,active_path,stamp,row["document_id"],stamp))
            c.execute("COMMIT")
            return [dict(r) for r in rows]
    def clear_expired_locks(self):
        """Clear stale lock metadata without modifying indexed document state."""
        stamp=now()
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            cur=c.execute("""UPDATE documents SET lock_token='',lock_expires_at='',updated_at=?
                WHERE status<>'processing' AND lock_expires_at<>'' AND lock_expires_at<=?""",(stamp,stamp))
            c.execute("COMMIT")
            return cur.rowcount
    def add_document(self,data):
        stamp=now()
        with self.connect() as c:
            c.execute("""INSERT INTO documents(document_id,filename,sha256,stored_path,page_count,chunk_count,status,index_version,created_at,updated_at)
            VALUES(?,?,?,?,?,?,'indexed',?,?,?) ON CONFLICT(document_id) DO UPDATE SET filename=excluded.filename,
            stored_path=excluded.stored_path,page_count=excluded.page_count,chunk_count=excluded.chunk_count,status='indexed',
            index_version=excluded.index_version,error='',lock_token='',lock_expires_at='',updated_at=excluded.updated_at""",
            (data["document_id"],data["filename"],data["sha256"],data["stored_path"],data["page_count"],data["chunk_count"],data.get("index_version",""),stamp,stamp))
    def update_document(self,doc_id,**fields):
        allowed={"page_count","chunk_count","status","error","index_version","stored_path","filename","pending_upload_path"}
        fields={k:v for k,v in fields.items() if k in allowed}
        if not fields:return
        fields["updated_at"]=now()
        with self.connect() as c:c.execute("UPDATE documents SET "+",".join(f"{k}=?" for k in fields)+" WHERE document_id=?",(*fields.values(),doc_id))
    def get_document_by_hash(self,digest):
        with self.connect() as c:r=c.execute("SELECT * FROM documents WHERE sha256=?",(digest,)).fetchone();return dict(r) if r else None
    def get_document(self,doc_id):
        with self.connect() as c:r=c.execute("SELECT * FROM documents WHERE document_id=?",(doc_id,)).fetchone();return dict(r) if r else None
    def list_documents(self):
        with self.connect() as c:return [dict(r) for r in c.execute("SELECT * FROM documents ORDER BY created_at DESC")]
    def pending_documents(self):
        with self.connect() as c:return [dict(r) for r in c.execute("SELECT * FROM documents WHERE status IN ('pending','processing','failed') ORDER BY created_at")]
    def claim_document_deletion(self,doc_id):
        stamp=now()
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            row=c.execute("SELECT * FROM documents WHERE document_id=?",(doc_id,)).fetchone()
            if not row:
                c.execute("COMMIT");return None
            if row["status"]=="processing" and row["lock_expires_at"] and row["lock_expires_at"]>stamp:
                c.execute("ROLLBACK");raise RuntimeError("Cannot delete a document while it is being indexed.")
            cur=c.execute("UPDATE documents SET pre_ingestion_status=status,status='deleting',lock_token='',lock_expires_at='',updated_at=? WHERE document_id=? AND status<>'deleting'",(stamp,doc_id))
            if cur.rowcount!=1:
                c.execute("ROLLBACK");raise RuntimeError("Document deletion is already in progress.")
            c.execute("COMMIT");return dict(row)
    def restore_document_after_delete_failure(self,doc_id,status):
        with self.connect() as c:
            c.execute("UPDATE documents SET status=?,updated_at=? WHERE document_id=? AND status='deleting'",(status,now(),doc_id))
    def delete_document(self,doc_id):
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            c.execute("DELETE FROM documents WHERE document_id=?",(doc_id,))
            c.execute("DELETE FROM document_chunks WHERE document_id=?",(doc_id,))
            if getattr(self,"fts_available",False):
                c.execute("DELETE FROM document_chunks_fts WHERE document_id=?",(doc_id,))
            c.execute("COMMIT")
    def enqueue_cleanup(self,doc_id,job_type,payload):
        import uuid
        with self.connect() as c:
            c.execute("INSERT OR IGNORE INTO cleanup_jobs(job_id,document_id,job_type,payload_json,created_at) VALUES(?,?,?,?,?)",
                      (uuid.uuid4().hex,doc_id,job_type,json.dumps(payload,sort_keys=True),now()))
    def list_cleanup_jobs(self):
        with self.connect() as c:return [dict(r) for r in c.execute("SELECT * FROM cleanup_jobs ORDER BY created_at")]
    def finish_cleanup_job(self,job_id):
        with self.connect() as c:c.execute("DELETE FROM cleanup_jobs WHERE job_id=?",(job_id,))
    def fail_cleanup_job(self,job_id,error):
        with self.connect() as c:c.execute("UPDATE cleanup_jobs SET attempts=attempts+1,last_error=? WHERE job_id=?",(str(error)[:1000],job_id))
    def orphaned_vector_candidates(self):
        """Return active document identities/versions for Chroma reconciliation."""
        with self.connect() as c:return {r["document_id"]:{"version":r["index_version"],"status":r["status"]}
            for r in c.execute("SELECT document_id,index_version,status FROM documents WHERE status='processing' OR (status='indexed' AND index_version<>'')")}
    def replace_chunks(self,doc_id,filename,version,chunks):
        stamp=now()
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            old_ids=[r["chunk_id"] for r in c.execute("SELECT chunk_id FROM document_chunks WHERE document_id=? AND version=?",(doc_id,version))]
            if getattr(self,"fts_available",False) and old_ids:
                c.executemany("DELETE FROM document_chunks_fts WHERE chunk_id=?",[(x,) for x in old_ids])
            c.execute("DELETE FROM document_chunks WHERE document_id=? AND version=?",(doc_id,version))
            for item in chunks:
                cid=item["chunk_id"];page=int(item["page"]);content=item["content"]
                c.execute("INSERT INTO document_chunks(chunk_id,document_id,filename,page,content,version,created_at,source_location,sheet,row_start,row_end) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (cid,doc_id,filename,page,content,version,stamp,item.get("source_location", ""),item.get("sheet", ""),item.get("row_start"),item.get("row_end")))
                if getattr(self,"fts_available",True):c.execute("INSERT INTO document_chunks_fts(chunk_id,document_id,filename,page,content) VALUES(?,?,?,?,?)",(cid,doc_id,filename,page,content))
            c.execute("COMMIT")
    def delete_chunk_version(self,doc_id,version):
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            ids=[r["chunk_id"] for r in c.execute("SELECT chunk_id FROM document_chunks WHERE document_id=? AND version=?",(doc_id,version))]
            if getattr(self,"fts_available",False) and ids:c.executemany("DELETE FROM document_chunks_fts WHERE chunk_id=?",[(x,) for x in ids])
            c.execute("DELETE FROM document_chunks WHERE document_id=? AND version=?",(doc_id,version));c.execute("COMMIT")
    def delete_old_chunk_versions(self,doc_id,keep_version):
        with self.connect() as c:
            old=[r["chunk_id"] for r in c.execute("SELECT chunk_id FROM document_chunks WHERE document_id=? AND version<>?",(doc_id,keep_version))]
            if old:
                if getattr(self,"fts_available",False):c.executemany("DELETE FROM document_chunks_fts WHERE chunk_id=?",[(x,) for x in old])
                c.execute("DELETE FROM document_chunks WHERE document_id=? AND version<>?",(doc_id,keep_version))
    def check_fts_integrity(self):
        if not getattr(self,"fts_available",False):return {"available":False,"ok":False,"reason":"FTS5 unavailable"}
        try:
            with self.connect() as c:
                c.execute("INSERT INTO document_chunks_fts(document_chunks_fts) VALUES('integrity-check')")
                fts_count=c.execute("SELECT COUNT(*) FROM document_chunks_fts").fetchone()[0]
                chunk_count=c.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
            return {"available":True,"ok":fts_count==chunk_count,"fts_rows":fts_count,"chunk_rows":chunk_count}
        except sqlite3.OperationalError as exc:return {"available":True,"ok":False,"reason":str(exc)}
    def optimize_fts(self):
        if not getattr(self,"fts_available",False):return False
        try:
            with self.connect() as c:c.execute("INSERT INTO document_chunks_fts(document_chunks_fts) VALUES('optimize')")
            return True
        except sqlite3.OperationalError:return False
    def keyword_search(self,query,limit=24,document_ids=None):
        if not getattr(self,"fts_available",False):return self.keyword_search_fallback(query,limit,document_ids)
        raw=(query or "").strip()
        tokens=re.findall(r"[\w]+",raw,flags=re.UNICODE)
        if not tokens:return []
        max_terms=settings.keyword_max_terms
        terms=tokens[:max_terms]
        # Preserve explicitly quoted phrases while also matching individual terms.
        phrases=re.findall(r'"([^"]{2,})"',raw) if settings.keyword_phrase_search else []
        clauses=['"'+t.replace('"','""')+'"' for t in terms]
        clauses += ['"'+phrase.replace('"','""')+'"' for phrase in phrases[:5]]
        # Preserve identifiers such as KLU-2028, 2024/25 and AB123 as exact phrases.
        identifiers=re.findall(r"(?=[A-Za-z0-9._/-]*[A-Za-z])(?=[A-Za-z0-9._/-]*\d)[A-Za-z0-9][A-Za-z0-9._/-]{2,}",raw)
        clauses += ['"'+item.replace('"','""')+'"' for item in identifiers[:8]]
        # A full quoted expression prioritizes exact multi-token phrases; standalone
        # numeric/alpha identifiers remain intact as single FTS terms.
        if settings.keyword_phrase_search and len(tokens)>1 and not phrases:
            clauses.insert(0,'"'+raw.replace('"','""')+'"')
        match=" OR ".join(dict.fromkeys(clauses))
        sql="""SELECT f.chunk_id,f.document_id,f.filename,f.page,f.content,c.source_location,c.sheet,c.row_start,c.row_end,
            bm25(document_chunks_fts) AS rank
            FROM document_chunks_fts f
            JOIN document_chunks c ON c.chunk_id=f.chunk_id
            JOIN documents d ON d.document_id=f.document_id
              AND d.index_version=c.version AND d.status IN ('indexed','processing')"""
        params=[match];where=["document_chunks_fts MATCH ?"]
        if document_ids:
            where.append("f.document_id IN ("+",".join("?" for _ in document_ids)+")");params.extend(document_ids)
        sql+=" WHERE "+" AND ".join(where)+" ORDER BY rank LIMIT ?";params.append(limit)
        try:
            with self.connect() as c:rows=c.execute(sql,params).fetchall()
            scored=[]
            query_terms=set(t.lower() for t in terms)
            for r in rows:
                words=set(re.findall(r"[\w]+",r["content"].lower(),flags=re.UNICODE))
                coverage=len(query_terms & words)/max(1,len(query_terms))
                scored.append({"chunk_id":r["chunk_id"],"document_id":r["document_id"],"source":r["filename"],
                    "page":r["page"],"source_location":r["source_location"],"sheet":r["sheet"],
                    "row_start":r["row_start"],"row_end":r["row_end"],"content":r["content"],
                    "keyword_rank":len(scored)+1,"keyword_score":coverage})
            return scored
        except sqlite3.OperationalError:
            return self.keyword_search_fallback(raw,limit,document_ids)
    def keyword_search_fallback(self,query,limit=24,document_ids=None):
        terms=set(re.findall(r"[\w]+",(query or "").lower()))
        if not terms:return []
        sql="SELECT c.* FROM document_chunks c JOIN documents d ON d.document_id=c.document_id AND d.index_version=c.version AND d.status IN ('indexed','processing')";params=[]
        if document_ids:sql+=" WHERE c.document_id IN ("+",".join("?" for _ in document_ids)+")";params.extend(document_ids)
        with self.connect() as c:rows=c.execute(sql,params).fetchall()
        scored=[]
        for r in rows:
            words=set(re.findall(r"[\w]+",r["content"].lower()));score=len(terms&words)/max(1,len(terms))
            if score:scored.append((score,r))
        scored.sort(key=lambda x:x[0],reverse=True)
        return [{"chunk_id":r["chunk_id"],"document_id":r["document_id"],"source":r["filename"],"page":r["page"],"source_location":r["source_location"],"sheet":r["sheet"],
            "row_start":r["row_start"],"row_end":r["row_end"],"content":r["content"],"keyword_score":s} for s,r in scored[:limit]]
    def ensure_conversation(self,cid,title="New chat",document_ids=None):
        stamp=now()
        with self.connect() as c:
            c.execute("INSERT OR IGNORE INTO conversations(conversation_id,title,document_ids_json,created_at,updated_at) VALUES(?,?,?,?,?)",(cid,title,json.dumps(document_ids or []),stamp,stamp))
            if document_ids is not None:c.execute("UPDATE conversations SET document_ids_json=?,updated_at=? WHERE conversation_id=?",(json.dumps(document_ids),stamp,cid))
    def update_conversation(self,cid,**fields):
        allowed={"title","summary","document_ids_json"};fields={k:v for k,v in fields.items() if k in allowed}
        if fields:
            fields["updated_at"]=now()
            with self.connect() as c:c.execute("UPDATE conversations SET "+",".join(f"{k}=?" for k in fields)+" WHERE conversation_id=?",(*fields.values(),cid))
    def add_message(self,cid,role,content,sources=None):
        self.ensure_conversation(cid);stamp=now()
        with self.connect() as c:
            c.execute("INSERT INTO messages(conversation_id,role,content,sources_json,created_at) VALUES(?,?,?,?,?)",(cid,role,content,json.dumps(sources or [],ensure_ascii=False),stamp))
            if role=="user":c.execute("UPDATE conversations SET title=CASE WHEN title='New chat' THEN ? ELSE title END,updated_at=? WHERE conversation_id=?",(content[:60],stamp,cid))
            else:c.execute("UPDATE conversations SET updated_at=? WHERE conversation_id=?",(stamp,cid))
    def get_messages(self,cid,limit=30):
        with self.connect() as c:rows=c.execute("SELECT role,content,sources_json,created_at FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT ?",(cid,limit)).fetchall()
        return [{"role":r["role"],"content":r["content"],"sources":json.loads(r["sources_json"]),"created_at":r["created_at"]} for r in reversed(rows)]
    def list_conversations(self):
        with self.connect() as c:return [dict(r) for r in c.execute("SELECT * FROM conversations ORDER BY updated_at DESC")]
    def delete_conversation(self,cid):
        with self.connect() as c:c.execute("DELETE FROM conversations WHERE conversation_id=?",(cid,))
    def rename_conversation(self,cid,title):
        title=(title or "").strip()
        if not title:raise ValueError("Conversation title cannot be empty.")
        self.update_conversation(cid,title=title[:100])
    def update_last_assistant_message(self,cid,content,sources=None):
        with self.connect() as c:
            row=c.execute("SELECT id FROM messages WHERE conversation_id=? AND role='assistant' ORDER BY id DESC LIMIT 1",(cid,)).fetchone()
            if not row:return False
            c.execute("UPDATE messages SET content=?,sources_json=? WHERE id=?",(content,json.dumps(sources or [],ensure_ascii=False),row["id"]))
            c.execute("UPDATE conversations SET updated_at=? WHERE conversation_id=?",(now(),cid))
            return True
