"""Bounded LangGraph workflow with independent semantic/keyword branches and evidence verification."""
from langgraph.graph import StateGraph,END
from src.graph.state import RAGState
from src.graph import nodes
from src.graph.routing import after_relevance,after_generation,after_verification,route_intent,after_document_workflow
from src.config import settings
import time,logging,uuid,atexit
from concurrent.futures import TimeoutError as FutureTimeout
from src.graph.bounded_executor import BoundedExecutor
from pathlib import Path
log=logging.getLogger(__name__)
_checkpoint_context=None
_checkpoint_saver=None

def _get_checkpoint_saver():
    global _checkpoint_context,_checkpoint_saver
    if _checkpoint_saver is not None:return _checkpoint_saver
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        checkpoint_path=settings.project_root/"data"/"langgraph_checkpoints.sqlite3"
        checkpoint_path.parent.mkdir(parents=True,exist_ok=True)
        _checkpoint_context=SqliteSaver.from_conn_string(str(checkpoint_path))
        _checkpoint_saver=_checkpoint_context.__enter__()
        _checkpoint_saver.setup()
        atexit.register(_checkpoint_context.__exit__,None,None,None)
        log.info("Persistent LangGraph checkpointing enabled: %s",checkpoint_path)
    except Exception as exc:
        log.warning("Persistent LangGraph checkpointing unavailable; continuing without it: %s",exc)
        _checkpoint_context=None;_checkpoint_saver=None
    return _checkpoint_saver

def _error_kind(exc):
    text=str(exc).lower()
    if any(x in text for x in ("timeout","timed out","deadline exceeded")):return "timeout"
    if any(x in text for x in ("resource exhausted","quota exceeded","daily limit")):return "quota_exceeded"
    if any(x in text for x in ("429","rate limit","too many requests")):return "rate_limited"
    if any(x in text for x in ("api key","unauthenticated","unauthorized","permission denied","401","403")):return "authentication_error"
    if any(x in text for x in ("model not found","unknown model","unsupported model")):return "model_error"
    if any(x in text for x in ("sqlite","database is locked","disk i/o","storage","chroma","vector store")):return "storage_error"
    if any(x in text for x in ("json","parse","invalid response","validation")):return "invalid_model_response"
    if "embedding" in text:return "embedding_error"
    return "component_failure"
# Thread cancellation is cooperative. This executor retains capacity until a timed-out
# running function really exits and rejects work when running+queued capacity is exhausted.
_NODE_EXECUTOR=BoundedExecutor(settings.graph_max_workers,settings.graph_max_pending,
                               thread_name_prefix="documind-node")

def _timed_node(name,fn):
    def invoke(state):
        started=time.perf_counter()
        future=_NODE_EXECUTOR.submit(fn,state)
        if future is None:
            message="The graph is at its concurrency limit. Please retry shortly."
            if name=="semantic_retriever":
                result={"semantic_results":[],"semantic_error":message,"semantic_error_code":"graph_busy"}
            elif name=="keyword_retriever":
                result={"keyword_results":[],"keyword_error":message,"keyword_error_code":"graph_busy"}
            else:
                result={"status":"error","error_code":"graph_busy","error":message}
            elapsed=time.perf_counter()-started
            timings=dict(state.get("node_timings") or {})
            timings[name]=round(elapsed,4)
            result["node_timings"]=timings
            result["workflow_trace"]=(state.get("workflow_trace") or [])+[{
                "node":name,"status":"rejected_backpressure","seconds":round(elapsed,4)}]
            return result
        try:
            result=future.result(timeout=settings.graph_node_timeout_seconds)
            if not isinstance(result,dict):raise TypeError(f"Graph node {name} must return a dictionary.")
        except FutureTimeout:
            # This only cancels work that has not started. The bounded semaphore remains
            # held for running work until its completion callback executes.
            future.cancel()
            elapsed=time.perf_counter()-started
            if name=="semantic_retriever":
                result={"semantic_results":[],"semantic_error":f"{name} exceeded its {settings.graph_node_timeout_seconds}s timeout."}
            elif name=="keyword_retriever":
                result={"keyword_results":[],"keyword_error":f"{name} exceeded its {settings.graph_node_timeout_seconds}s timeout."}
            else:
                result={"status":"error","error_code":"node_timeout",
                    "error":f"Graph node {name} exceeded its {settings.graph_node_timeout_seconds}s timeout.",
                    "retryable":True}
        except Exception as exc:
            result={"status":"error","error_code":_error_kind(exc),
                "error":f"Graph node {name} failed: {type(exc).__name__}: {exc}"}
        elapsed=time.perf_counter()-started
        # LangGraph runs semantic and keyword branches concurrently. They must update
        # distinct state keys; aggregate their timings only at the fusion node.
        if name=="semantic_retriever":
            result["semantic_node_seconds"]=round(elapsed,4)
            return result
        if name=="keyword_retriever":
            result["keyword_node_seconds"]=round(elapsed,4)
            return result
        timings=dict(state.get("node_timings") or {})
        if name=="result_fusion":
            if state.get("semantic_node_seconds") is not None:
                timings["semantic_retriever"]=state["semantic_node_seconds"]
            if state.get("keyword_node_seconds") is not None:
                timings["keyword_retriever"]=state["keyword_node_seconds"]
        timings[name]=round(elapsed,4)
        result["node_timings"]=timings
        if "workflow_trace" not in result:
            result["workflow_trace"]=(state.get("workflow_trace") or [])+[
                {"node":name,"status":result.get("status","success"),"seconds":round(elapsed,4)}]
        return result
    return invoke

def build_rag_graph(retrieval_fn=None,generation_fn=None,rewrite_fn=None,*,checkpointing=False):
    generate_fn=generation_fn or nodes.answer_generation
    rewrite_fn=rewrite_fn or nodes.rewrite_query
    def safe_retrieve(s):
        try:
            out=retrieval_fn(s)
            if not isinstance(out,dict):raise TypeError("Retriever must return a dictionary.")
            return out
        except Exception as exc:return {"documents":[],"status":"error","error_code":_error_kind(exc),"error":f"Retrieval failed: {exc}"}
    def safe_semantic(s):
        try:
            out=nodes.semantic_retriever(s);out["semantic_error"]="";return out
        except Exception as exc:return {"semantic_results":[],"semantic_error":f"Semantic retrieval failed: {exc}"}
    def safe_keyword(s):
        try:
            out=nodes.keyword_retriever(s);out["keyword_error"]="";return out
        except Exception as exc:return {"keyword_results":[],"keyword_error":f"Keyword retrieval failed: {exc}"}
    def safe_fusion(s):
        semantic=s.get("semantic_results") or []
        keyword=s.get("keyword_results") or []
        errors=[x for x in (s.get("semantic_error"),s.get("keyword_error")) if x]
        if not semantic and not keyword and errors:
            structured=[{"branch":"semantic" if "Semantic" in x else "keyword","error":x} for x in errors]
            return {"fused_results":[],"status":"error",
                    "error":"Both retrieval branches failed: "+"; ".join(errors),
                    "error_code":"both_retrieval_branches_failed","retrieval_errors":structured,
                    "semantic_error":s.get("semantic_error",""),"keyword_error":s.get("keyword_error",""),
                    "workflow_trace":(s.get("workflow_trace") or [])+[{"node":"retrieval_fusion","status":"error","errors":structured}]}
        try:
            out=nodes.result_fusion(s)
            out["retrieval_errors"]=[]
            if s.get("semantic_error"):out["retrieval_errors"].append({"branch":"semantic","error":s["semantic_error"]})
            if s.get("keyword_error"):out["retrieval_errors"].append({"branch":"keyword","error":s["keyword_error"]})
            out["status"]="partial" if errors else "success"
            return out
        except Exception as exc:return {"status":"error","error":f"Result fusion failed: {exc}"}
    def safe_rerank(s):
        if s.get("status")=="error":return {"documents":[],"sources":[]}
        try:
            out=nodes.reranker(s)
            docs=out.get("documents",[])
            fallback=next((d.get("rerank_error") for d in docs if d.get("rerank_status")=="fallback"),"")
            out["reranker_status"]="fallback" if fallback else ("disabled" if docs and docs[0].get("rerank_status")=="disabled" else "success")
            out["reranker_error"]=fallback or ""
            return out
        except Exception as exc:
            # Optional reranking must never make retrieval unavailable.
            return {"documents":s.get("fused_results",[])[:settings.retrieval_top_k],
                    "sources":[],"reranker_status":"fallback","reranker_error":str(exc),
                    "rerank_latency":0.0}
    def grade(s):
        if s.get("status")=="error":return {"relevance_grade":"error"}
        out=nodes.relevance_grade(s)
        out["workflow_trace"]=(s.get("workflow_trace") or [])+[{"node":"retrieval_grade","result":out.get("relevance_grade")}]
        return out
    def rewrite_safe(s):
        try:return rewrite_fn(s)
        except Exception as exc:return {"retrieval_query":s.get("question",""),"retry_count":s.get("retry_count",0)+1,"error":f"Query rewrite failed: {exc}"}
    def generate_safe(s):
        try:
            out=generate_fn(s)
            if not isinstance(out,dict):raise TypeError("Generator must return a dictionary.")
            if (s.get("answer_retry_count",0)>0 and s.get("answer") and
                    str(out.get("answer","")).strip()==str(s.get("answer","")).strip()):
                return {"status":"error","error_code":"repeated_unverified_generation",
                        "error":"Regeneration repeated the same answer after a verification failure.",
                        "answer":"I could not produce a corrected answer that passed evidence verification. Please review the cited source passages.",
                        "workflow_trace":(s.get("workflow_trace") or [])+[{"node":"generation","status":"repeated_unverified_answer"}]}
            out["workflow_trace"]=(s.get("workflow_trace") or [])+[{"node":"generation","status":out.get("status","unknown")}]
            return out
        except Exception as exc:return {"status":"error","error_code":_error_kind(exc),"error":f"Answer generation failed: {exc}",
            "answer":"Gemini could not complete the response. Check API configuration and logs."}
    def extract_safe(s):
        try:return nodes.claim_extraction(s)
        except Exception as exc:return {"status":"unverified","error":f"Claim extraction failed: {exc}","extracted_claims":[]}
    def verify_safe(s):
        try:
            out=nodes.claim_verification(s)
            out["workflow_trace"]=(s.get("workflow_trace") or [])+[{"node":"claim_verification","status":out.get("status","unknown")}]
            return out
        except Exception as exc:return {"status":"unverified","error":f"Claim verification failed: {exc}","verification":{"claims_valid":False},
            "answer_feedback":str(exc)}
    def citation_safe(s):
        try:
            out=nodes.citation_validation(s)
            out["workflow_trace"]=(s.get("workflow_trace") or [])+[{"node":"citation_validation","status":out.get("status","unknown")}]
            return out
        except Exception as exc:return {"status":"unverified","error":f"Citation validation failed: {exc}",
            "answer_feedback":str(exc)}
    def prepare_regeneration(s):
        return {"answer_retry_count":s.get("answer_retry_count",0)+1,
                "workflow_trace":(s.get("workflow_trace") or [])+[{"node":"answer_retry","attempt":s.get("answer_retry_count",0)+1}]}
    def error(s):
        return {"status":"error","error_code":s.get("error_code","retrieval_or_generation_failure"),
                "answer":"The RAG workflow could not complete. "+str(s.get("error") or "A retrieval or generation component failed.")+
                    " Check the application logs and try again.",
                "error":s.get("error","Unknown workflow error."),"retrieval_errors":s.get("retrieval_errors",[]),
                "semantic_error":s.get("semantic_error",""),"keyword_error":s.get("keyword_error",""),
                "workflow_trace":(s.get("workflow_trace") or [])+[{"node":"error","error_code":s.get("error_code","retrieval_or_generation_failure")}]}
    g=StateGraph(RAGState)
    for name,fn in (("understand",nodes.query_understanding),("summary_workflow",nodes.summary_workflow),
                    ("comparison_workflow",nodes.comparison_workflow),("contextualize",nodes.contextualize),
                    ("grade",grade),("rewrite",rewrite_safe),("context_builder",nodes.build_context),
                    ("generate",generate_safe),("claim_extractor",extract_safe),("claim_verifier",verify_safe),
                    ("citation_validator",citation_safe),("regenerate",prepare_regeneration),("fallback",nodes.fallback),("error",error)):
        g.add_node(name,_timed_node(name,fn))
    g.set_entry_point("understand")
    g.add_conditional_edges("understand",route_intent,
        {"summary":"summary_workflow","comparison":"comparison_workflow",
         "question":"contextualize","error":"error"})
    g.add_conditional_edges("summary_workflow",after_document_workflow,
        {"error":"error","verify":"claim_extractor"})
    g.add_conditional_edges("comparison_workflow",after_document_workflow,
        {"error":"error","verify":"claim_extractor"})
    if retrieval_fn:
        g.add_node("retrieve",_timed_node("retrieve",safe_retrieve))
        g.add_edge("contextualize","retrieve");g.add_edge("rewrite","retrieve");g.add_edge("retrieve","grade")
    else:
        g.add_node("semantic_retriever",_timed_node("semantic_retriever",safe_semantic))
        g.add_node("keyword_retriever",_timed_node("keyword_retriever",safe_keyword))
        g.add_node("result_fusion",_timed_node("result_fusion",safe_fusion))
        g.add_node("reranker",_timed_node("reranker",safe_rerank))
        g.add_edge("contextualize", "semantic_retriever")
        g.add_edge("contextualize", "keyword_retriever")
        g.add_edge("rewrite", "semantic_retriever")
        g.add_edge("rewrite", "keyword_retriever")
        g.add_edge(["semantic_retriever","keyword_retriever"],"result_fusion")
        g.add_edge("result_fusion","reranker");g.add_edge("reranker","grade")
    g.add_conditional_edges("grade",after_relevance,{"generate":"context_builder","rewrite":"rewrite","fallback":"fallback","error":"error"})
    g.add_edge("context_builder","generate")
    g.add_conditional_edges("generate",after_generation,{"verify":"claim_extractor","end":END,"error":"error"})
    g.add_edge("claim_extractor","claim_verifier")
    g.add_edge("claim_verifier","citation_validator")
    g.add_conditional_edges("citation_validator",after_verification,{"end":END,"regenerate":"regenerate","fallback":"fallback"})
    g.add_edge("regenerate","generate")
    g.add_edge("fallback",END);g.add_edge("error",END)
    saver=_get_checkpoint_saver() if checkpointing else None
    return g.compile(checkpointer=saver) if saver is not None else g.compile()
_graph=None
def run_rag(question,history=None,document_ids=None,thread_id=None):
    global _graph
    if not question or not question.strip():return {"answer":"Please enter a question.","sources":[],"status":"error","error":"Question cannot be empty."}
    try:
        if _graph is None:_graph=build_rag_graph(checkpointing=True)
        started=time.perf_counter()
        initial={"question":question,"history":history or [],"document_ids":document_ids or [],
                 "retry_count":0,"answer_retry_count":0}
        invoke_config={"configurable":{"thread_id":str(thread_id or "ephemeral-"+uuid.uuid4().hex)}}
        result=_graph.invoke(initial,config=invoke_config)
        total=time.perf_counter()-started
        output={k:result.get(k,default) for k,default in (("answer",""),("sources",[]),("status","success"),
                ("error",""),("error_code",""),("verification",{}),("claims",[]),("retrieval_errors",[]),
                ("reranker_status","unknown"),("reranker_error",""),("workflow_trace",[]),
                ("semantic_error",""),("keyword_error",""),("relevance_diagnostics",{}),("intent",""))}
        output["latency"]={"semantic":result.get("semantic_latency",0),"keyword":result.get("keyword_latency",0),
            "fusion":result.get("fusion_latency",0),"rerank":result.get("rerank_latency",0),
            "generation":result.get("generation_latency",0),"claim_extraction":result.get("claim_extraction_latency",0),
            "verification":result.get("verification_latency",0),
            "node_timings":result.get("node_timings",{}),"total":total}
        return output
    except Exception as exc:return {"answer":"The RAG workflow encountered an unexpected error.","sources":[],
        "status":"error","error_code":_error_kind(exc),"error":str(exc)}
