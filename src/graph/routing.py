"""Named graph routing functions with explicit bounded retry policies."""
from src.config import settings
def after_relevance(state):
    if state.get("status")=="error":return "error"
    if state.get("relevance_grade")=="relevant":return "generate"
    if state.get("retry_count",0)<settings.max_retrieval_retries:return "rewrite"
    return "fallback"
def after_generation(state):
    if state.get("status")=="generated":return "verify"
    if state.get("status")=="success":return "end"
    return "error"
def after_verification(state):
    if state.get("status")=="success":return "end"
    if state.get("answer_retry_count",0)<settings.max_answer_retries:return "regenerate"
    return "fallback"


def route_intent(state):
    """Route classified user intent to its dedicated workflow."""
    if state.get("status")=="error":return "error"
    intent=state.get("intent","document_question")
    if intent=="summary":return "summary"
    if intent=="comparison":return "comparison"
    return "question"

def after_document_workflow(state):
    """Do not send failed summary/comparison results into claim verification."""
    return "error" if state.get("status")=="error" else "verify"
