"""Validated project settings. All filesystem paths are anchored to the project root."""
from __future__ import annotations
import math, os, sys
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv
PROJECT_ROOT=Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT/".env")
def _int(name,default,minimum=0):
    raw=os.getenv(name,str(default)).strip()
    try:value=int(raw)
    except ValueError as exc:raise ValueError(f"{name} must be an integer.") from exc
    if value<minimum:raise ValueError(f"{name} must be >= {minimum}.")
    return value
def _float(name,default,low=0.0,high=1.0):
    raw=os.getenv(name,str(default)).strip()
    try:value=float(raw)
    except ValueError as exc:raise ValueError(f"{name} must be numeric.") from exc
    if not math.isfinite(value) or not low<=value<=high:raise ValueError(f"{name} must be between {low} and {high}.")
    return value
def _signed_float(name,default):
    raw=os.getenv(name,str(default)).strip()
    try:value=float(raw)
    except ValueError as exc:raise ValueError(f"{name} must be numeric.") from exc
    if not math.isfinite(value):raise ValueError(f"{name} must be finite.")
    return value
def _path(name,default):
    value=Path(os.getenv(name,default)).expanduser()
    return (PROJECT_ROOT/value).resolve() if not value.is_absolute() else value.resolve()
@dataclass(frozen=True)
class Settings:
    project_root:Path=PROJECT_ROOT
    gemini_api_key:str=os.getenv("GEMINI_API_KEY","").strip()
    gemini_model:str=os.getenv("GEMINI_MODEL","gemini-2.0-flash").strip()
    gemini_timeout_seconds:int=_int("GEMINI_TIMEOUT_SECONDS",45,5)
    gemini_max_retries:int=_int("GEMINI_MAX_RETRIES",3,0)
    graph_node_timeout_seconds:int=_int("GRAPH_NODE_TIMEOUT_SECONDS",90,5)
    graph_max_workers:int=_int("GRAPH_MAX_WORKERS",8,1)
    graph_max_pending:int=_int("GRAPH_MAX_PENDING",8,0)
    hf_embedding_model:str=os.getenv("HF_EMBEDDING_MODEL","sentence-transformers/all-MiniLM-L6-v2").strip()
    reranker_model:str=os.getenv("RERANKER_MODEL","cross-encoder/ms-marco-MiniLM-L-6-v2").strip()
    reranker_score_calibration:str=os.getenv("RERANKER_SCORE_CALIBRATION","sigmoid").strip().lower()
    chunk_size:int=_int("CHUNK_SIZE",900,100)
    chunk_overlap:int=_int("CHUNK_OVERLAP",150,0)
    retrieval_top_k:int=_int("RETRIEVAL_TOP_K",6,1)
    candidate_pool:int=_int("CANDIDATE_POOL",24,2)
    reranker_candidate_count:int=_int("RERANKER_CANDIDATE_COUNT",24,1)
    keyword_max_terms:int=_int("KEYWORD_MAX_TERMS",20,1)
    keyword_phrase_search:bool=os.getenv("KEYWORD_PHRASE_SEARCH","true").lower() in {"1","true","yes"}
    semantic_weight:float=_float("SEMANTIC_WEIGHT",1.0,0.0,5.0)
    keyword_weight:float=_float("KEYWORD_WEIGHT",1.0,0.0,5.0)
    similarity_threshold:float=_float("SIMILARITY_THRESHOLD",0.22,0.0,1.0)
    lexical_threshold:float=_float("LEXICAL_THRESHOLD",0.18,0.0,1.0)
    rerank_relevance_threshold:float=_signed_float("RERANK_RELEVANCE_THRESHOLD",0.45)
    max_retrieval_retries:int=_int("MAX_RETRIEVAL_RETRIES",1,0)
    max_answer_retries:int=_int("MAX_ANSWER_RETRIES",0,0)
    max_history_messages:int=_int("MAX_HISTORY_MESSAGES",10,1)
    max_history_context_tokens:int=_int("MAX_HISTORY_CONTEXT_TOKENS",3000,256)
    max_context_chars:int=_int("MAX_CONTEXT_CHARS",18000,1000)
    max_upload_mb:int=_int("MAX_UPLOAD_MB",25,1)
    max_pdf_pages:int=_int("MAX_PDF_PAGES",500,1)
    max_query_results:int=_int("MAX_QUERY_RESULTS",8,1)
    reranker_enabled:bool=os.getenv("RERANKER_ENABLED","true").lower() in {"1","true","yes"}
    ocr_enabled:bool=os.getenv("OCR_ENABLED","false").lower() in {"1","true","yes"}
    ocr_timeout_seconds:int=_int("OCR_TIMEOUT_SECONDS",30,1)
    ocr_max_pixels:int=_int("OCR_MAX_PIXELS",4000000,100000)
    ocr_min_confidence:float=_float("OCR_MIN_CONFIDENCE",45.0,0.0,100.0)
    ocr_max_memory_mb:int=_int("OCR_MAX_MEMORY_MB",128,16)
    rrf_k:int=_int("RRF_K",60,1)
    hybrid_search:bool=os.getenv("HYBRID_SEARCH","true").lower() in {"1","true","yes"}
    processing_lock_minutes:int=_int("PROCESSING_LOCK_MINUTES",60,1)
    upload_dir:Path=_path("UPLOAD_DIR","data/uploads")
    chroma_dir:Path=_path("CHROMA_DIR","data/chroma_db")
    sqlite_path:Path=_path("SQLITE_PATH","data/documind.sqlite3")
    def __post_init__(self):
        if self.chunk_overlap>=self.chunk_size:raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        if self.semantic_weight+self.keyword_weight<=0:raise ValueError("At least one retrieval weight must be positive.")
        if not self.gemini_model or not self.hf_embedding_model:raise ValueError("Model names cannot be empty.")
        if self.reranker_score_calibration not in {"sigmoid","none"}:
            raise ValueError("RERANKER_SCORE_CALIBRATION must be sigmoid or none.")
    def ensure_directories(self):
        for p in (self.upload_dir,self.chroma_dir,self.sqlite_path.parent):p.mkdir(parents=True,exist_ok=True)
    def validate_runtime(self,exact_patch=False):
        if sys.version_info[:2]!=(3,14):raise RuntimeError(f"Expected Python 3.14.x; found {sys.version.split()[0]}.")
        if exact_patch and sys.version_info[:3]!=(3,14,6):raise RuntimeError(f"Expected Python 3.14.6; found {sys.version.split()[0]}.")
settings=Settings()
