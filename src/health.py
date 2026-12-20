"""Component-level local health checks and explicitly opt-in external AI diagnostics."""
from __future__ import annotations

import importlib.util
import sqlite3
import time

from src.config import settings


def _dependency_status(module_name: str) -> dict:
    try:
        available = importlib.util.find_spec(module_name) is not None
        return {"available": available}
    except (ImportError, ValueError, AttributeError) as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def health_check(*, deep_components: bool = False) -> dict:
    """Check local components only. Does not call Gemini or another external service."""
    result = {
        "status": "ok", "python_target": "3.14.6", "paths": {},
        "dependencies": {}, "components": {},
        "external_services": {"gemini": {"checked": False, "reason": "Live check is opt-in."}},
    }
    for name, path in (("uploads", settings.upload_dir), ("chroma", settings.chroma_dir),
                       ("sqlite", settings.sqlite_path.parent)):
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".documind-healthcheck"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            result["paths"][name] = {"available": True, "writable": True}
        except Exception as exc:
            result["paths"][name] = {"available": False, "writable": False,
                                     "error": f"{type(exc).__name__}: {exc}"}
            result["status"] = "degraded"

    modules = ("streamlit", "pypdf", "langgraph", "langchain_google_genai",
               "langchain_chroma", "langchain_huggingface", "chromadb", "sentence_transformers")
    for module in modules:
        state = _dependency_status(module)
        result["dependencies"][module] = state["available"]
        if not state["available"]:
            result["status"] = "degraded"

    # SQLite is checked independently of path writability.
    try:
        with sqlite3.connect(f"file:{settings.sqlite_path.resolve()}?mode=rw", uri=True, timeout=3) as conn:
            integrity = conn.execute("PRAGMA quick_check").fetchone()
            result["components"]["sqlite"] = {
                "available": bool(integrity and integrity[0] == "ok"),
                "integrity": integrity[0] if integrity else "no result",
            }
            if not integrity or integrity[0] != "ok":
                result["status"] = "degraded"
    except Exception as exc:
        result["components"]["sqlite"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
        result["status"] = "degraded"

    # Opening the local Chroma collection does not load the embedding model or call Gemini.
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        collection = client.get_collection("documind_documents")
        result["components"]["chroma"] = {"available": True, "collection": "documind_documents",
                                             "vector_count": collection.count()}
    except Exception as exc:
        result["components"]["chroma"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
        result["status"] = "degraded"

    result["components"]["embedding_model"] = {
        "configured_model": settings.hf_embedding_model,
        "dependency_available": result["dependencies"].get("langchain_huggingface", False),
        "loaded_and_probed": False,
    }
    if deep_components:
        started = time.perf_counter()
        try:
            from src.embeddings import get_embeddings
            vector = get_embeddings().embed_query("DocuMind local embedding health check")
            result["components"]["embedding_model"].update(
                {"available": bool(vector), "loaded_and_probed": True,
                 "dimensions": len(vector), "latency_seconds": round(time.perf_counter() - started, 3)})
            if not vector:
                result["status"] = "degraded"
        except Exception as exc:
            result["components"]["embedding_model"].update(
                {"available": False, "loaded_and_probed": True,
                 "error": f"{type(exc).__name__}: {exc}"})
            result["status"] = "degraded"

    if settings.ocr_enabled:
        try:
            import pytesseract
            version = str(pytesseract.get_tesseract_version())
            result["components"]["tesseract"] = {"available": True, "version": version}
        except Exception as exc:
            result["components"]["tesseract"] = {"available": False,
                                                   "error": f"{type(exc).__name__}: {exc}"}
            result["status"] = "degraded"
    else:
        result["components"]["tesseract"] = {"enabled": False, "checked": False}

    result["gemini_key_configured"] = bool(settings.gemini_api_key)
    try:
        import psutil
        result["process_memory_mb"] = round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    except Exception:
        result["process_memory_mb"] = None
    return result


def check_gemini_connectivity() -> dict:
    """Explicit live Gemini diagnostic; call only after a user requests it."""
    if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
        return {"checked": True, "available": False, "error": "GEMINI_API_KEY is not configured."}
    started = time.perf_counter()
    try:
        from src.generation.llm import get_llm
        response = get_llm().invoke("Reply with OK.")
        content = getattr(response, "content", response)
        if not content:
            raise RuntimeError("Gemini returned an empty response.")
        return {"checked": True, "available": True,
                "latency_seconds": round(time.perf_counter() - started, 3),
                "model": settings.gemini_model}
    except Exception as exc:
        return {"checked": True, "available": False,
                "latency_seconds": round(time.perf_counter() - started, 3),
                "error_type": type(exc).__name__, "error": str(exc)}
