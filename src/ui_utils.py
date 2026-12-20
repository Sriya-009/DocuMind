"""Small deterministic helpers used by the Streamlit document library."""
from pathlib import Path


def document_size_bytes(document: dict) -> int:
    """Return the original source file's byte size, not a chunk-count estimate."""
    raw_path = document.get("stored_path") or document.get("pending_upload_path")
    if raw_path:
        try:
            return Path(raw_path).stat().st_size
        except (OSError, TypeError, ValueError):
            pass
    try:
        return max(0, int(document.get("file_size_bytes") or document.get("size_bytes") or 0))
    except (TypeError, ValueError):
        return 0
