
"""Small, independently testable LangGraph nodes."""

from src.generation.llm import get_llm
from src.retrieval.retriever import (
    retrieve,
    semantic_retrieve,
    keyword_retrieve,
    fuse_results,
    rerank_results,
)
from src.generation.rag_chain import (
    generate_answer,
    extract_claims,
    verify_extracted_claims,
)
from src.generation.citation_validator import validate_claim_level_citations
from src.config import settings
from src.services import get_db
from src.ingestion.document_loader import load_document
from src.generation.document_tools import summarize_document, compare_documents
from pathlib import Path
import time
from src.graph.prompts import QUERY_CONTEXT_PROMPT, QUERY_REWRITE_PROMPT


def _invoke(prompt):
    value = getattr(get_llm().invoke(prompt), "content", "")

    if isinstance(value, list):
        value = " ".join(
            str(x.get("text", x)) if isinstance(x, dict) else str(x)
            for x in value
        )

    return str(value).strip().strip('"')


def query_understanding(s):
    q = (s.get("question") or "").strip()

    if not q:
        return {"status": "error", "error": "Question cannot be empty."}

    lower = q.lower()

    intent = (
        "comparison"
        if any(x in lower for x in ("compare", "difference", "versus", "vs."))
        else "summary"
        if any(x in lower for x in ("summarize", "summary", "overview", "key points"))
        else "definition"
        if any(x in lower for x in ("what is", "define", "meaning of"))
        else "document_question"
    )

    return {
        "intent": intent,
        "retrieval_query": q,
        "retry_count": s.get("retry_count", 0),
        "answer_retry_count": s.get("answer_retry_count", 0),
        "retry_metadata": {
            "retrieval_retries": s.get("retry_count", 0),
            "answer_retries": s.get("answer_retry_count", 0),
        },
    }


def _selected_document_records(s):
    ids = set(s.get("document_ids") or [])

    records = [
        r for r in get_db().list_documents()
        if r.get("status") == "indexed"
        and (not ids or r.get("document_id") in ids)
    ]

    if ids:
        found = {r["document_id"] for r in records}
        missing = ids - found

        if missing:
            raise ValueError(
                "One or more selected documents are unavailable or not indexed."
            )

    if not records:
        raise ValueError("Select at least one indexed document.")

    return records


def _document_evidence(records):
    evidence = []

    for record in records:
        pages = load_document(
            Path(record["stored_path"]).read_bytes(),
            record["filename"],
        )

        for page in pages:
            evidence.append({
                "source": record["filename"],
                "page": page.get("page", 1),
                "source_location": page.get("source_location", ""),
                "content": page["text"],
                "document_id": record["document_id"],
                "sheet": page.get("sheet"),
                "row_start": page.get("row_start"),
                "row_end": page.get("row_end"),
            })

    return evidence


def summary_workflow(s):
    started = time.perf_counter()

    try:
        records = _selected_document_records(s)
        summaries = []

        for record in records:
            summary = summarize_document(
                record["stored_path"],
                scope="entire document",
                mode="detailed",
            )
            summaries.append(f"## {record['filename']}\n{summary}")

        evidence = _document_evidence(records)

        return {
            "answer": "\n\n".join(summaries),
            "documents": evidence,
            "sources": evidence,
            "status": "generated",
            "intent": "summary",
            "generation_latency": time.perf_counter() - started,
            "workflow_trace": (s.get("workflow_trace") or []) + [{
                "node": "summary_workflow",
                "status": "generated",
                "documents": len(records),
            }],
        }

    except Exception as exc:
        return {
            "status": "error",
            "error_code": "summary_workflow_failed",
            "error": str(exc),
            "answer": "The document summary could not be completed.",
            "generation_latency": time.perf_counter() - started,
        }


def comparison_workflow(s):
    started = time.perf_counter()

    try:
        records = _selected_document_records(s)

        if len(records) < 2:
            raise ValueError(
                "Select at least two indexed documents to compare."
            )

        answer = compare_documents(records)
        evidence = _document_evidence(records)

        return {
            "answer": answer,
            "documents": evidence,
            "sources": evidence,
            "status": "generated",
            "intent": "comparison",
            "generation_latency": time.perf_counter() - started,
            "workflow_trace": (s.get("workflow_trace") or []) + [{
                "node": "comparison_workflow",
                "status": "generated",
                "documents": len(records),
            }],
        }

    except Exception as exc:
        return {
            "status": "error",
            "error_code": "comparison_workflow_failed",
            "error": str(exc),
            "answer": "The selected documents could not be compared.",
            "generation_latency": time.perf_counter() - started,
        }


def contextualize(s):
    history = s.get("history") or []

    if not history:
        return {"retrieval_query": s.get("question", "")}

    recent = "\n".join(
        f"{m.get('role')}: {m.get('content')}"
        for m in history[-8:]
    )

    try:
        return {
            "retrieval_query": _invoke(
                QUERY_CONTEXT_PROMPT
                + "\nConversation:\n"
                + recent
                + "\nLatest question: "
                + s.get("question", "")
            ) or s.get("question", "")
        }

    except Exception as exc:
        return {
            "retrieval_query": s.get("question", ""),
            "error": f"Contextualization fallback: {exc}",
        }


def semantic_retriever(s):
    start = time.perf_counter()

    result = semantic_retrieve(
        s.get("retrieval_query") or s.get("question", ""),
        document_ids=s.get("document_ids") or None,
    )

    return {
        "semantic_results": result,
        "semantic_error": "",
        "semantic_latency": time.perf_counter() - start,
    }


def keyword_retriever(s):
    start = time.perf_counter()

    result = keyword_retrieve(
        s.get("retrieval_query") or s.get("question", ""),
        document_ids=s.get("document_ids") or None,
    )

    return {
        "keyword_results": result,
        "keyword_error": "",
        "keyword_latency": time.perf_counter() - start,
    }


def result_fusion(s):
    start = time.perf_counter()

    return {
        "fused_results": fuse_results(
            s.get("semantic_results", []),
            s.get("keyword_results", []),
        ),
        "fusion_latency": time.perf_counter() - start,
    }


def reranker(s):
    start = time.perf_counter()
    query = s.get("retrieval_query") or s.get("question", "")

    docs = rerank_results(query, s.get("fused_results", []))

    fallback = next(
        (
            d.get("rerank_error")
            for d in docs
            if d.get("rerank_status") == "fallback"
        ),
        "",
    )

    return {
        "documents": docs,
        "rerank_latency": time.perf_counter() - start,
        "reranker_status": (
            "fallback"
            if fallback
            else (
                "disabled"
                if docs and docs[0].get("rerank_status") == "disabled"
                else "success"
            )
        ),
        "reranker_error": fallback,
        "sources": [
            {
                k: d[k]
                for k in (
                    "source", "page", "source_location", "sheet",
                    "row_start", "row_end", "score", "semantic_score",
                    "keyword_score", "rerank_score", "content",
                    "document_id", "duplicate_sources",
                )
                if k in d
            }
            for d in docs
        ],
    }


def hybrid_retrieve(s):
    semantic = semantic_retriever(s)
    keyword = keyword_retriever(s)

    fused = result_fusion({**s, **semantic, **keyword})

    return reranker({
        **s,
        **semantic,
        **keyword,
        **fused,
    })


def relevance_grade(s):
    """Accept passages only on independent evidence scores, never rank alone."""

    docs = s.get("documents") or []
    relevant = []
    decisions = []

    for rank, d in enumerate(docs, 1):
        semantic = float(
            d.get("semantic_score", d.get("score", 0)) or 0
        )
        keyword = float(d.get("keyword_score", 0) or 0)
        rerank = d.get("rerank_score")

        rerank_ok = (
            rerank is not None
            and float(rerank) >= settings.rerank_relevance_threshold
            and d.get("rerank_status") == "success"
        )

        semantic_ok = semantic >= settings.similarity_threshold
        lexical_ok = keyword >= settings.lexical_threshold

        accepted = semantic_ok or lexical_ok or rerank_ok

        basis = [
            name
            for name, ok in (
                ("semantic_threshold", semantic_ok),
                ("keyword_threshold", lexical_ok),
                ("rerank_threshold", rerank_ok),
            )
            if ok
        ]

        decisions.append({
            "rank": rank,
            "document_id": d.get("document_id"),
            "accepted": accepted,
            "basis": basis,
            "semantic_score": semantic,
            "keyword_score": keyword,
            "rerank_score": rerank,
        })

        if accepted:
            relevant.append(d)

    return {
        "documents": relevant,
        "relevance_grade": "relevant" if relevant else "irrelevant",
        "relevance_diagnostics": {
            "candidate_count": len(docs),
            "accepted_count": len(relevant),
            "decision_basis": "independent_score_thresholds",
            "thresholds": {
                "semantic": settings.similarity_threshold,
                "keyword": settings.lexical_threshold,
                "reranker": settings.rerank_relevance_threshold,
            },
            "decisions": decisions,
        },
        "sources": [
            {
                k: d[k]
                for k in (
                    "source", "page", "source_location", "sheet",
                    "row_start", "row_end", "score", "semantic_score",
                    "keyword_score", "rerank_score", "content",
                    "document_id", "duplicate_sources",
                )
                if k in d
            }
            for d in relevant
        ],
    }


def rewrite_query(s):
    prompt = (
        QUERY_REWRITE_PROMPT
        + "\nQuestion: "
        + s.get("question", "")
        + "\nPrevious query: "
        + s.get("retrieval_query", "")
    )

    try:
        q = _invoke(prompt)

    except Exception as exc:
        return {
            "retry_count": s.get("retry_count", 0) + 1,
            "retrieval_query": s.get("question", ""),
            "error": f"Query rewrite failed: {exc}",
        }

    return {
        "retrieval_query": q or s.get("question", ""),
        "retry_count": s.get("retry_count", 0) + 1,
    }


def build_context(s):
    docs = s.get("documents") or []
    remaining = settings.max_context_chars
    selected = []

    for d in docs:
        item = dict(d)
        item["content"] = item.get("content", "")[:remaining]

        if not item["content"]:
            break

        selected.append(item)
        remaining -= len(item["content"])

        if remaining <= 0:
            break

    return {"documents": selected}


def answer_generation(s):
    start = time.perf_counter()

    answer = generate_answer(
        s.get("question", ""),
        s.get("retrieval_query", ""),
        s.get("documents", []),
        s.get("history", []),
        s.get("answer_feedback", ""),
    )

    return {
        "answer": answer,
        "status": "generated",
        "generation_latency": time.perf_counter() - start,
    }


def claim_extraction(s):
    start = time.perf_counter()

    claims = extract_claims(s.get("answer", ""))

    return {
        "extracted_claims": claims,
        "claim_extraction_latency": time.perf_counter() - start,
    }


def claim_verification(s):
    start = time.perf_counter()

    audit = verify_extracted_claims(
        s.get("extracted_claims", []),
        s.get("documents", []),
        s.get("answer", ""),
    )

    print("\n========== DOCUMIND VERIFICATION DEBUG ==========")
    print("QUESTION:", s.get("question"))
    print("ANSWER:", s.get("answer"))
    print("EXTRACTED CLAIMS:", s.get("extracted_claims"))
    print("VERIFIED CLAIMS:", audit.get("claims"))
    print("CLAIMS VALID:", audit.get("claims_valid"))
    print("VERIFICATION REASON:", audit.get("reason"))
    print("SENTENCE MAPPINGS:", audit.get("sentence_claim_mappings"))
    print("=================================================\n")

    elapsed = time.perf_counter() - start
    status = "claims_verified" if audit.get("claims_valid") else "unverified"

    return {
        "verification": audit,
        "claims": audit.get("claims", []),
        "status": status,
        "answer_feedback": audit.get("reason", "Verification failed."),
        "verification_latency": elapsed,
    }


def citation_validation(s):
    audit = dict(s.get("verification") or {})

    check = validate_claim_level_citations(
        s.get("answer", ""),
        s.get("documents", []),
        audit.get("claims", []),
        audit.get("sentence_claim_mappings", []),
    )

    audit["citation_validation"] = check
    audit["valid"] = (
        bool(audit.get("claims_valid"))
        and bool(check.get("valid"))
    )

    print("\n========== FINAL CITATION VALIDATION ==========")
    print("ANSWER:", s.get("answer"))
    print("CLAIMS VALID:", audit.get("claims_valid"))
    print("CITATION RESULT:", check)
    print("FINAL VALID:", audit["valid"])
    print("===============================================\n")

    if not audit["valid"]:
        audit["reason"] = (
            "Claim support or deterministic citation validation failed."
        )

    return {
        "verification": audit,
        "status": "success" if audit["valid"] else "unverified",
    }


def fallback(s):
    return {
        "answer": (
            "I couldn't find sufficient verified evidence in the selected "
            "documents. Please inspect the retrieved passages or ask a more "
            "specific question."
        ),
        "status": "no_evidence",
        "verification": {
            "valid": False,
            "reason": "Insufficient relevant evidence.",
        },
    }
