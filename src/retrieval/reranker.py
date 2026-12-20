"""Optional local cross-encoder reranker with observable graceful fallback."""
from functools import lru_cache
import logging
from src.config import settings
log=logging.getLogger(__name__)

@lru_cache(maxsize=1)
def _model():
    """Initialize once; exceptions remain visible to rerank() for diagnostics."""
    try:
        from sentence_transformers import CrossEncoder
        model=CrossEncoder(settings.reranker_model)
        log.info("CrossEncoder initialized: %s",settings.reranker_model)
        return model
    except Exception as exc:
        log.exception("CrossEncoder initialization/download failed for %s",settings.reranker_model)
        raise RuntimeError(f"Reranker initialization failed ({settings.reranker_model}): {exc}") from exc

def rerank(query,documents,top_n=None):
    limit=top_n or settings.retrieval_top_k
    if not documents:return []
    if not settings.reranker_enabled:
        return [{**d,"rerank_status":"disabled"} for d in documents[:limit]]
    try:
        model=_model()
        pairs=[(query,d.get("content","")) for d in documents]
        scores=model.predict(pairs,show_progress_bar=False)
        ranked=[]
        for d,score in zip(documents,scores):
            raw_score=float(score)
            if settings.reranker_score_calibration=="sigmoid":
                calibrated=(1.0/(1.0+__import__("math").exp(-max(-30.0,min(30.0,raw_score)))))
            elif settings.reranker_score_calibration=="none":
                calibrated=raw_score
            else:
                raise ValueError("RERANKER_SCORE_CALIBRATION must be sigmoid or none.")
            item=dict(d);item["rerank_raw_score"]=raw_score
            item["rerank_score"]=calibrated;item["rerank_status"]="success";ranked.append(item)
        if len(ranked)!=len(documents):
            raise RuntimeError(f"CrossEncoder returned {len(ranked)} scores for {len(documents)} passages.")
        ranked=sorted(ranked,key=lambda x:x["rerank_score"],reverse=True)
        for rank,item in enumerate(ranked,1):item["rerank_rank"]=rank
        return ranked[:limit]
    except Exception as exc:
        log.warning("Cross-encoder reranking unavailable; using RRF order. reason=%s",exc,exc_info=True)
        return [{**d,"rerank_status":"fallback","rerank_error":str(exc)[:500]}
                for d in sorted(documents,key=lambda x:x.get("rrf_score",0),reverse=True)[:limit]]
