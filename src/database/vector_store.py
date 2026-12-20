"""Chroma adapter with versioned staging writes and validated snapshots."""
from __future__ import annotations

import logging
import shutil
import sqlite3
import threading
from pathlib import Path

from langchain_chroma import Chroma
from src.config import settings
from src.embeddings import get_embeddings

log = logging.getLogger(__name__)


class VectorStore:
    _io_lock = threading.RLock()

    def __init__(self, collection_name="documind_documents", persist_directory=None):
        settings.ensure_directories()
        self.persist_directory = Path(persist_directory or settings.chroma_dir)
        self.collection_name = collection_name
        self.store = Chroma(
            collection_name=collection_name,
            embedding_function=get_embeddings(),
            persist_directory=str(self.persist_directory),
        )

    def add_documents(self, documents, ids):
        with self._io_lock:
            self.store.add_documents(documents, ids=ids)

    def similarity_search(self, query, k=None, filter=None):
        return self.store.similarity_search_with_relevance_scores(
            query, k=k or settings.retrieval_top_k, filter=filter
        )

    def count(self):
        return self.store._collection.count()

    def count_version(self, doc_id, version):
        result = self.store.get(
            where={"$and": [{"document_id": doc_id}, {"index_version": version}]},
            include=["metadatas"],
        )
        return len(result.get("ids", []))

    def delete_document_version(self, doc_id, version):
        with self._io_lock:
            self.store.delete(where={"$and": [{"document_id": doc_id}, {"index_version": version}]})

    def activate_version(self, doc_id, version):
        with self._io_lock:
            result = self.store.get(where={"document_id": doc_id}, include=["metadatas"])
            old = [rid for rid, meta in zip(result.get("ids", []), result.get("metadatas", []))
                   if meta.get("index_version") != version]
            if old:
                self.store.delete(ids=old)

    def delete_document(self, document_id):
        with self._io_lock:
            self.store.delete(where={"document_id": document_id})

    def all_records(self):
        """Return vector IDs and metadata for startup consistency reconciliation."""
        result = self.store.get(include=["metadatas"])
        return list(zip(result.get("ids", []), result.get("metadatas", [])))

    def delete_ids(self, ids):
        if ids:
            with self._io_lock:
                self.store.delete(ids=list(ids))

    @staticmethod
    def _validate_snapshot_directory(path: Path, collection_name: str):
        """Validate both the Chroma SQLite file and the copied collection."""
        db_path = path / "chroma.sqlite3"
        if not db_path.is_file():
            raise RuntimeError("Chroma snapshot is incomplete: chroma.sqlite3 is missing.")
        connection = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
        try:
            result = connection.execute("PRAGMA integrity_check").fetchone()
            if not result or result[0] != "ok":
                raise RuntimeError(f"Chroma snapshot SQLite integrity check failed: {result}")
        finally:
            connection.close()

        client = None
        collection = None
        try:
            import chromadb
            client = chromadb.PersistentClient(path=str(path))
            collection = client.get_collection(collection_name)
            count = collection.count()
            # Force a metadata read so a structurally present but unreadable collection
            # cannot be marked as a valid snapshot.
            collection.get(limit=1, include=["metadatas"])
        except Exception as exc:
            raise RuntimeError(
                f"Copied Chroma snapshot could not reopen collection '{collection_name}': "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        finally:
            # On Windows, SQLite handles held by the validation client can prevent
            # the validated staging directory from being renamed into place.
            if client is not None:
                try:
                    client._system.stop()
                except Exception:
                    log.debug("Could not explicitly stop temporary Chroma validation client.", exc_info=True)
            collection = None
            client = None
        return {"sqlite_integrity": "ok", "collection": collection_name, "vector_count": count}

    def snapshot(self, destination):
        """Create a validated snapshot without replacing the previous valid copy on failure."""
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(target.name + ".partial")
        previous = target.with_name(target.name + ".previous")

        with self._io_lock:
            client = getattr(self.store, "_client", None)
            persist = getattr(client, "persist", None)
            if callable(persist):
                try:
                    persist()
                except Exception:
                    log.exception("Chroma persistence failed; refusing to create a backup snapshot.")
                    raise RuntimeError("Chroma persistence failed; backup snapshot was aborted.") from None

            if temp.exists():
                shutil.rmtree(temp) if temp.is_dir() else temp.unlink()
            try:
                shutil.copytree(self.persist_directory, temp)
                validation = self._validate_snapshot_directory(temp, self.collection_name)

                # Keep the last valid snapshot until the new validated directory is installed.
                if previous.exists():
                    shutil.rmtree(previous) if previous.is_dir() else previous.unlink()
                had_target = target.exists()
                if had_target:
                    target.replace(previous)
                try:
                    temp.replace(target)
                except Exception:
                    if had_target and previous.exists() and not target.exists():
                        previous.replace(target)
                    raise
                if previous.exists():
                    shutil.rmtree(previous) if previous.is_dir() else previous.unlink()
                log.info("Chroma snapshot validated: %s", validation)
                return target
            except Exception:
                log.exception("Chroma snapshot creation or validation failed; previous snapshot preserved.")
                if temp.exists():
                    shutil.rmtree(temp, ignore_errors=True)
                raise
