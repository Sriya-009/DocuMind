"""Independent semantic and FTS5 retrieval, weighted RRF and optional cross-encoder ranking."""
from __future__ import annotations
from src.config import settings
from src.services import get_vector_store,get_db
from src.retrieval.search import keyword_search
from src.retrieval.reranker import rerank
def semantic_retrieve(query,top_k=None,document_ids=None):
    if not query or not query.strip():return []
    pool=top_k or max(settings.candidate_pool,settings.reranker_candidate_count)
    records=get_db().list_documents();known={d["document_id"] for d in records}
    active={d["document_id"]:d.get("index_version","") for d in records
            if d.get("status") in {"indexed","processing"} and d.get("index_version")}
    filt={"document_id":{"$in":document_ids}} if document_ids and len(document_ids)>1 else ({"document_id":document_ids[0]} if document_ids else None)
    raw=get_vector_store().similarity_search(query,k=pool,filter=filt)
    output=[]
    for rank,(doc,score) in enumerate(raw,1):
        meta=doc.metadata or {};doc_id=meta.get("document_id","");version=active.get(doc_id,"")
        # SQLite is authoritative: reject orphan vectors, missing-version vectors,
        # stale versions and vectors for documents without a currently active index.
        if doc_id not in known or not version:continue
        if meta.get("index_version") != version:continue
        output.append({"chunk_id":meta.get("vector_id"),"document_id":doc_id,"source":meta.get("source","Unknown"),
            "page":int(meta.get("page",0)),"source_location":meta.get("source_location",""),
            "sheet":meta.get("sheet"),"row_start":meta.get("row_start"),"row_end":meta.get("row_end"),
            "content":doc.page_content,"score":float(score),"semantic_score":float(score),"semantic_rank":rank})
    return output
def keyword_retrieve(query,top_k=None,document_ids=None):
    return keyword_search(query,top_k=top_k or max(settings.candidate_pool,settings.reranker_candidate_count),document_ids=document_ids)
def _key(item):
    # Deduplicate repeated passage text even when independent ingestion runs assigned
    # different vector IDs. Keep all source references on the fused record.
    import hashlib,re
    normalized=re.sub(r"\s+"," ",item.get("content","").strip().casefold())
    if normalized:
        return ("passage",hashlib.sha256(normalized.encode("utf-8")).hexdigest())
    return ("chunk",str(item.get("chunk_id") or id(item)))

def fuse_results(semantic,keyword,top_k=None):
    pool=top_k or max(settings.candidate_pool,settings.reranker_candidate_count);fused={}
    for source,weight,rank_key,score_key in (
        (semantic,settings.semantic_weight,"semantic_rank","semantic_score"),
        (keyword,settings.keyword_weight,"keyword_rank","keyword_score")):
        for rank,item in enumerate(source,1):
            key=_key(item)
            source_ref={k:item.get(k) for k in ("source","page","source_location","document_id")
                        if item.get(k) is not None}
            if key not in fused:
                fused[key]=dict(item);fused[key]["duplicate_sources"]=[source_ref] if source_ref else []
            else:
                existing=fused[key]
                if source_ref and source_ref not in existing["duplicate_sources"]:
                    existing["duplicate_sources"].append(source_ref)
                for k,v in item.items():
                    if k not in {"content","source","page","source_location","document_id","chunk_id"}:
                        existing.setdefault(k,v)
            fused[key]["rrf_score"]=fused[key].get("rrf_score",0.0)+weight/(settings.rrf_k+rank)
            fused[key][rank_key]=rank
            if score_key in item:
                fused[key][score_key]=max(float(fused[key].get(score_key,0) or 0),float(item[score_key] or 0))
    return sorted(fused.values(),key=lambda x:x.get("rrf_score",0),reverse=True)[:pool]

def rerank_results(query,candidates,top_k=None):
    return rerank(query,candidates,top_n=top_k or settings.retrieval_top_k)
def retrieve(query:str,top_k:int|None=None,document_ids:list[str]|None=None)->list[dict]:
    if not query or not query.strip():return []
    pool=max(top_k or settings.retrieval_top_k,settings.candidate_pool,settings.reranker_candidate_count)
    errors=[]
    try:semantic=semantic_retrieve(query,pool,document_ids)
    except Exception as exc:
        semantic=[];errors.append({"branch":"semantic","error":str(exc)[:500]})
    try:keyword=keyword_retrieve(query,pool,document_ids)
    except Exception as exc:
        keyword=[];errors.append({"branch":"keyword","error":str(exc)[:500]})
    # Enforce scope again after both branches, protecting against backend filter drift.
    allowed=set(document_ids or [])
    if allowed:
        semantic=[d for d in semantic if d.get("document_id") in allowed]
        keyword=[d for d in keyword if d.get("document_id") in allowed]
    if not semantic and not keyword and errors:
        raise RuntimeError("Both retrieval branches failed: "+"; ".join(f"{e['branch']}: {e['error']}" for e in errors))
    fused=fuse_results(semantic,keyword,pool)
    ranked=rerank_results(query,fused,top_k)
    for item in ranked:item["retrieval_errors"]=errors
    # Retain a compact run-level diagnostic on each passage for UI/evaluation.
    for item in ranked:
        item["retrieval_diagnostics"]={"semantic_candidates":len(semantic),"keyword_candidates":len(keyword),
            "fused_candidates":len(fused),"reranked_candidates":len(ranked),
            "failed_branches":[entry["branch"] for entry in errors]}
    return ranked
