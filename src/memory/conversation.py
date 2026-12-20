"""Persistent conversation memory with summaries, history trimming and document-aware filters."""
import json
from src.database.document_store import DocumentStore
from src.config import settings
_db=None
def _db_instance():
    global _db
    if _db is None:_db=DocumentStore()
    return _db
def get_history(conversation_id,limit=None):
    return _db_instance().get_messages(conversation_id,limit=settings.max_history_messages*2 if limit is None else limit)
def get_context(conversation_id):
    db=_db_instance();record=next((c for c in db.list_conversations() if c["conversation_id"]==conversation_id),{})
    messages=get_history(conversation_id,settings.max_history_messages)
    summary=record.get("summary","")
    budget=min(settings.max_context_chars,settings.max_history_context_tokens*4)
    system=[]
    if summary:
        system=[{"role":"system","content":"Conversation summary (context only, not document evidence): "+summary}]
    # Keep the newest complete turns within a conservative character-based token budget.
    used=sum(len(m.get("content","")) for m in system)
    selected=[]
    for message in reversed(messages):
        size=len(message.get("content",""))+24
        if selected and used+size>budget:break
        if not selected and size>budget:
            item=dict(message);item["content"]=item.get("content","")[-max(256,budget-24):]
            selected.append(item);break
        selected.append(message);used+=size
    selected.reverse()
    return system+selected
def save_turn(conversation_id,question,answer,sources=None,document_ids=None):
    db=_db_instance();db.ensure_conversation(conversation_id,document_ids=document_ids)
    db.add_message(conversation_id,"user",question);db.add_message(conversation_id,"assistant",answer,sources or [])
def set_conversation_documents(conversation_id,document_ids):
    _db_instance().ensure_conversation(conversation_id,document_ids=document_ids)
def rename_conversation(conversation_id,title):_db_instance().rename_conversation(conversation_id,title)
def delete_conversation(conversation_id):_db_instance().delete_conversation(conversation_id)
def export_conversation(conversation_id):
    record=next((c for c in _db_instance().list_conversations() if c["conversation_id"]==conversation_id),{})
    return {"title":record.get("title","Conversation"),"messages":get_history(conversation_id,limit=10000)}
def summarize_conversation(conversation_id,llm=None,force=False):
    db=_db_instance();messages=db.get_messages(conversation_id,limit=1000)
    if len(messages)<12 and not force:return ""
    if llm is None:
        from src.generation.llm import get_llm
        llm=get_llm()
    older=messages[:-8]
    if not older:return ""
    # Hierarchical compaction keeps long histories within model context limits.
    batches=[];current=[];size=0
    for message in older:
        block=f"{message['role']}: {message['content']}"
        if current and size+len(block)>10000:
            batches.append("\n".join(current));current=[];size=0
        current.append(block);size+=len(block)
    if current:batches.append("\n".join(current))
    partials=[]
    for batch in batches:
        prompt=("Summarize only the user's goals, decisions, stated preferences, unresolved questions and selected document IDs. "
                "Do not treat document facts as truth; preserve uncertainty and do not invent details.\n"+batch)
        response=llm.invoke(prompt);partials.append(str(getattr(response,"content",response))[:3500])
    if len(partials)>1:
        response=llm.invoke("Merge these conversation notes. Keep decisions, open tasks, constraints and document selections; remove repetition, do not invent.\n"+"\n---\n".join(partials))
        summary=str(getattr(response,"content",response))[:5000]
    else:summary=partials[0][:5000]
    db.update_conversation(conversation_id,summary=summary)
    return summary

def update_last_assistant_message(conversation_id,answer,sources=None):
    return _db_instance().update_last_assistant_message(conversation_id,answer,sources)


def export_conversation_markdown(conversation_id):
    data=export_conversation(conversation_id)
    lines=[f"# {data.get('title','Conversation')}",""]
    for message in data.get("messages",[]):
        role="You" if message.get("role")=="user" else "DocuMind AI"
        lines.extend([f"## {role}","",message.get("content",""),""])
        for source in message.get("sources",[]):
            lines.append(f"- Evidence: {source.get('source','Unknown')} · page {source.get('page','?')}")
    return "\n".join(lines).strip()+"\n"

def export_conversation_pdf(conversation_id):
    from io import BytesIO
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer
    from xml.sax.saxutils import escape
    data=export_conversation(conversation_id)
    stream=BytesIO()
    doc=SimpleDocTemplate(stream,pagesize=A4,rightMargin=18*mm,leftMargin=18*mm,topMargin=18*mm,bottomMargin=18*mm)
    styles=getSampleStyleSheet();story=[Paragraph(escape(data.get("title","Conversation")),styles["Title"]),Spacer(1,8)]
    for message in data.get("messages",[]):
        role="You" if message.get("role")=="user" else "DocuMind AI"
        story.append(Paragraph(escape(role),styles["Heading2"]))
        body=escape(message.get("content","")).replace("\n","<br/>")
        story.append(Paragraph(body or " ",styles["BodyText"]))
        for source in message.get("sources",[]):
            cite=f"Evidence: {source.get('source','Unknown')} · page {source.get('page','?')}"
            story.append(Paragraph(escape(cite),styles["Italic"]))
        story.append(Spacer(1,8))
    doc.build(story)
    return stream.getvalue()
