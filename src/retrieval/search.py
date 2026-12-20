"""FTS5/BM25 keyword retrieval with bounded exact identifier and numeric expansion."""
import re
from src.services import get_db

def _query_variants(query):
    raw=(query or "").strip()
    if not raw:return []
    variants=[raw]
    identifiers=re.findall(r"(?=[A-Za-z0-9._/-]*[A-Za-z])(?=[A-Za-z0-9._/-]*\d)[A-Za-z0-9][A-Za-z0-9._/-]{2,}",raw)
    variants.extend('"'+value+'"' for value in identifiers[:8])
    numeric_dates=re.findall(r"(?<![A-Za-z])(?:₹|\$|€|£)?\d{1,4}(?:[.,/]\d{1,4}){0,2}%?(?![A-Za-z])",raw)
    variants.extend('"'+value+'"' for value in numeric_dates[:10])
    quoted=re.findall(r'"([^"]{2,})"',raw)
    variants.extend('"'+value+'"' for value in quoted[:5])
    return list(dict.fromkeys(variants))

def keyword_search(query,top_k=None,document_ids=None):
    limit=top_k or 24
    db=get_db();merged={}
    for variant in _query_variants(query):
        for item in db.keyword_search(variant,limit=limit,document_ids=document_ids):
            key=item.get("chunk_id") or (item.get("document_id"),item.get("source_location"),item.get("content"))
            if key not in merged:
                merged[key]=dict(item);merged[key]["exact_query_match"]=(variant!=query)
            else:
                merged[key]["keyword_score"]=max(float(merged[key].get("keyword_score",0)),
                    float(item.get("keyword_score",0)))
                merged[key]["exact_query_match"]=True
    ranked=sorted(merged.values(),key=lambda x:(bool(x.get("exact_query_match")),
        float(x.get("keyword_score",0)),-int(x.get("keyword_rank",999999))),reverse=True)
    for rank,item in enumerate(ranked[:limit],1):item["keyword_rank"]=rank
    return ranked[:limit]
