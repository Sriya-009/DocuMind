"""Optional real-Chroma integration test; runs when project runtime dependencies exist."""
import threading

import pytest

chromadb = pytest.importorskip("chromadb")
pytest.importorskip("langchain_chroma")
pytest.importorskip("langchain_core")

from langchain_core.documents import Document
import src.database.vector_store as vector_module


class DeterministicTestEmbeddings:
    def embed_documents(self, texts):
        return [[float(len(text) % 7), 1.0, 0.5] for text in texts]

    def embed_query(self, text):
        return [float(len(text) % 7), 1.0, 0.5]


def test_real_chroma_concurrent_writes_and_validated_snapshots(tmp_path, monkeypatch):
    monkeypatch.setattr(vector_module, "get_embeddings", lambda: DeterministicTestEmbeddings())
    live_path = tmp_path / "live_chroma"
    store = vector_module.VectorStore(persist_directory=live_path)
    failures = []
    writer_done = threading.Event()

    def writer():
        try:
            for index in range(20):
                store.add_documents(
                    [Document(page_content=f"integration passage {index}",
                              metadata={"document_id": "integration", "index_version": "v1"})],
                    ids=[f"integration-{index}"],
                )
        except Exception as exc:  # surfaced in the test thread
            failures.append(exc)
        finally:
            writer_done.set()

    worker = threading.Thread(target=writer, daemon=True)
    worker.start()
    snapshots = []
    try:
        snapshot_index = 0
        while not writer_done.is_set() or snapshot_index == 0:
            target = tmp_path / f"snapshot-{snapshot_index}"
            store.snapshot(target)
            reopened = chromadb.PersistentClient(path=str(target))
            collection = reopened.get_collection("documind_documents")
            assert collection.count() >= 0
            collection.get(limit=1, include=["metadatas"])
            snapshots.append(target)
            snapshot_index += 1
            if writer_done.is_set() and snapshot_index >= 3:
                break
        worker.join(timeout=10)
        assert not worker.is_alive()
        assert not failures
        assert store.count() == 20
        final_snapshot = tmp_path / "snapshot-final"
        store.snapshot(final_snapshot)
        reopened = chromadb.PersistentClient(path=str(final_snapshot))
        assert reopened.get_collection("documind_documents").count() == 20
    finally:
        worker.join(timeout=10)
