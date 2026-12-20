from pathlib import Path

from src.ui_utils import document_size_bytes


def test_largest_first_uses_original_file_bytes_not_chunk_count(tmp_path):
    small = tmp_path / "small.pdf"
    large = tmp_path / "large.pdf"
    small.write_bytes(b"x" * 100)
    large.write_bytes(b"x" * 1000)
    docs = [
        {"filename": "many-chunks.pdf", "stored_path": str(small), "chunk_count": 500},
        {"filename": "large-file.pdf", "stored_path": str(large), "chunk_count": 2},
    ]
    assert sorted(docs, key=document_size_bytes, reverse=True)[0]["filename"] == "large-file.pdf"
    assert document_size_bytes(docs[0]) == 100


def test_document_size_uses_metadata_fallback_when_source_missing(tmp_path):
    missing = tmp_path / "missing.pdf"
    assert document_size_bytes({"stored_path": str(missing), "file_size_bytes": 321}) == 321
    assert document_size_bytes({"size_bytes": "123"}) == 123
    assert document_size_bytes({}) == 0


def test_all_current_frontend_version_labels_are_v342():
    app = Path(__file__).parents[1] / "app.py"
    source = app.read_text(encoding="utf-8")
    assert "V3.4.3" in source
    assert "V3.4</" not in source
    assert 'V3.4")' not in source


def test_repeated_timed_out_workers_apply_backpressure_then_recover():
    from concurrent.futures import TimeoutError
    from threading import Event
    from src.graph.bounded_executor import BoundedExecutor

    executor = BoundedExecutor(max_workers=2, max_pending=0)
    release = Event()
    started = [Event(), Event()]

    def blocked(index):
        started[index].set()
        release.wait(3)
        return index

    try:
        futures = [executor.submit(blocked, index) for index in range(2)]
        assert all(future is not None for future in futures)
        assert all(event.wait(1) for event in started)
        for future in futures:
            try:
                future.result(timeout=0.01)
            except TimeoutError:
                future.cancel()  # Running work remains charged against executor capacity.
        for _ in range(5):
            assert executor.submit(lambda: "must be rejected") is None
        release.set()
        assert [future.result(timeout=1) for future in futures] == [0, 1]
        recovered = executor.submit(lambda: "recovered")
        assert recovered is not None
        assert recovered.result(timeout=1) == "recovered"
    finally:
        release.set()
        executor.shutdown(wait=True)
