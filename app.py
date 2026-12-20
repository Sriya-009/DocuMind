"""DocuMind AI V3.4.3 — professional dashboard and reliability corrections."""
from __future__ import annotations
import json,uuid,logging,time
from pathlib import Path
import streamlit as st
from src.config import settings
from src.services import (ingest_document,get_db,get_vector_store,delete_document,reindex_document,
                          recover_ingestion,retry_failed_document,backfill_keyword_index)
from src.graph.rag_graph import run_rag
from src.memory.conversation import (get_context,get_history,save_turn,set_conversation_documents,
                                     rename_conversation,delete_conversation,export_conversation,export_conversation_markdown,
                                     export_conversation_pdf,summarize_conversation,update_last_assistant_message)
from src.memory.context_manager import build_history
from src.generation.document_tools import summarize_document,summarize_sections,compare_documents
from src.ingestion.document_loader import load_document
from src.health import health_check,check_gemini_connectivity
from src.ui_utils import document_size_bytes
from src.evaluation.evaluator import (precision_at_k,retrieval_recall_at_k,mean_reciprocal_rank,ndcg_at_k,
                                      calibrate_threshold,retrieval_comparison)
settings.ensure_directories()
logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s %(message)s")
log=logging.getLogger("documind.ui")
try:
    from logging.handlers import RotatingFileHandler
    log_dir=settings.project_root/"data"/"logs";log_dir.mkdir(parents=True,exist_ok=True)
    handler=RotatingFileHandler(log_dir/"documind.log",maxBytes=2_000_000,backupCount=5,encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    if not any(getattr(h,"baseFilename",None)==str((log_dir/"documind.log").resolve()) for h in log.handlers):
        log.addHandler(handler)
except Exception:
    logging.getLogger("documind.ui").exception("Could not initialize rotating file logging.")
st.set_page_config(page_title="DocuMind AI",page_icon="📚",layout="wide",initial_sidebar_state="expanded")
st.markdown("""<style>
:root{--dm-ink:#17243b;--dm-muted:#64748b;--dm-line:#e4eaf3;--dm-blue:#315ee7;--dm-surface:#fff;--dm-canvas:#f5f7fb}
html,body,[data-testid="stApp"],.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--dm-canvas)!important;color:var(--dm-ink)!important}
[data-testid="stHeader"]{background:rgba(245,247,251,.94)!important}
[data-testid="stMainBlockContainer"],.block-container{color:var(--dm-ink)!important;padding:1.25rem clamp(1rem,2.5vw,2.5rem) 3rem!important;max-width:1660px}
[data-testid="stMain"] p,[data-testid="stMain"] label,[data-testid="stMain"] span,[data-testid="stMain"] li,[data-testid="stMain"] h1,[data-testid="stMain"] h2,[data-testid="stMain"] h3,[data-testid="stMain"] h4{color:var(--dm-ink)}
[data-testid="stSidebar"],[data-testid="stSidebar"]>div:first-child{background:#fff!important;border-right:1px solid var(--dm-line)}
[data-testid="stSidebar"] .block-container{padding:1.15rem .95rem 2rem!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] span,[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,[data-testid="stSidebar"] h4{color:var(--dm-ink)!important}
.hero{overflow:hidden;padding:1.4rem 1.8rem;border:1px solid #dce5f4;border-radius:20px;background:radial-gradient(circle at 92% 8%,rgba(86,126,255,.15),transparent 30%),linear-gradient(120deg,#fff,#f0f4ff);margin:0 0 1.15rem;box-shadow:0 8px 28px rgba(25,48,90,.045)}
.hero h1{margin:0;color:var(--dm-ink)!important;font-size:clamp(1.55rem,2.7vw,2.05rem);font-weight:780;letter-spacing:-.045em;line-height:1.18}
.hero p{color:var(--dm-muted)!important;margin:.5rem 0 0;font-size:.96rem;max-width:780px;line-height:1.55}
.hero-kicker{color:var(--dm-blue)!important;font-size:.7rem;font-weight:850;letter-spacing:.13em;text-transform:uppercase;margin-bottom:.5rem}
[data-testid="stTabs"] [role="tablist"]{gap:.4rem;border-bottom:1px solid var(--dm-line);background:transparent}
[data-testid="stTabs"] button[role="tab"]{color:#53627a!important;border-radius:11px 11px 0 0;padding:.68rem .95rem;font-weight:680;border-bottom:2px solid transparent}
[data-testid="stTabs"] button[role="tab"]:hover{color:var(--dm-blue)!important;background:#edf2ff}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{color:var(--dm-blue)!important;border-bottom-color:var(--dm-blue)}
[data-testid="stTabs"] button[role="tab"] p{color:inherit!important}
div[data-testid="stChatMessage"]{border:1px solid var(--dm-line);border-radius:16px;padding:.95rem 1.05rem;background:#fff!important;box-shadow:0 3px 12px rgba(25,48,90,.035);margin-bottom:.75rem}
div[data-testid="stChatMessage"] *{color:var(--dm-ink)}
div[data-testid="stMetric"]{background:#fff!important;border:1px solid var(--dm-line);border-radius:16px;padding:1rem 1.05rem;box-shadow:0 5px 18px rgba(25,48,90,.04)}
div[data-testid="stMetricLabel"],div[data-testid="stMetricLabel"] *{color:var(--dm-muted)!important;font-weight:650}
div[data-testid="stMetricValue"],div[data-testid="stMetricValue"] *{color:var(--dm-ink)!important;font-weight:780}
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:650;min-height:2.55rem;border:1px solid #d8e1ef;transition:all .15s ease}
.stButton>button:not([kind="primary"]),.stDownloadButton>button{background:#fff!important;color:#24344d!important}
.stButton>button[kind="primary"]{background:var(--dm-blue)!important;border-color:var(--dm-blue)!important;color:#fff!important;box-shadow:0 5px 14px rgba(49,94,231,.18)}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#9eb4ef;transform:translateY(-1px)}
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stSelectbox"] [data-baseweb="select"]>div,[data-testid="stMultiSelect"] [data-baseweb="select"]>div,[data-testid="stNumberInput"] input,[data-testid="stChatInput"] textarea{background:#fff!important;color:var(--dm-ink)!important;border-color:#d5deeb!important;border-radius:10px!important}
[data-testid="stTextInput"] input::placeholder,[data-testid="stChatInput"] textarea::placeholder{color:#8794a8!important}
[data-testid="stExpander"]{border:1px solid var(--dm-line);border-radius:13px;background:#fff!important;overflow:hidden}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *{color:var(--dm-ink)!important}
[data-testid="stFileUploader"]{border:1px dashed #b8c8e2;border-radius:13px;background:#f8faff!important;padding:.4rem}
[data-testid="stFileUploader"] *{color:var(--dm-ink)!important}
[data-testid="stChatInput"]{border-color:#cbd6e8!important;border-radius:15px;box-shadow:0 5px 20px rgba(25,48,90,.07);background:#fff!important}
[data-testid="stAlert"]{border-radius:12px}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *{color:var(--dm-muted)!important}
[data-testid="stRadio"] label,[data-testid="stCheckbox"] label{color:var(--dm-ink)!important}
@media(max-width:800px){.block-container{padding:.8rem .75rem 2rem!important}.hero{padding:1.15rem 1.1rem;border-radius:15px}[data-testid="stTabs"] [role="tablist"]{overflow-x:auto;flex-wrap:nowrap}[data-testid="stTabs"] button[role="tab"]{padding:.55rem .7rem;font-size:.84rem;white-space:nowrap}div[data-testid="stMetric"]{padding:.75rem}}
</style>""",unsafe_allow_html=True)
db=get_db()

@st.cache_data(show_spinner=False, max_entries=24)
def _cached_document_pages(path_text: str, modified_ns: int, filename: str):
    """Avoid repeating expensive PDF/OCR/Office extraction on every Streamlit rerun."""
    return load_document(Path(path_text).read_bytes(), filename)

@st.cache_data(show_spinner=False, max_entries=32)
def _cached_pdf_page(path_text: str, modified_ns: int, page_number: int):
    import fitz
    with fitz.open(path_text) as pdf:
        pix=pdf[page_number-1].get_pixmap(matrix=fitz.Matrix(1.25,1.25))
        return pix.tobytes("png")

def _process_startup_maintenance():
    """Run storage recovery and reconciliation only when an administrator requests it."""
    report={"backup":None,"recovery":None,"keyword_backfill":[],"restore_recovery":[]}
    try:
        from src.database.backup import backup_if_due,recover_interrupted_restores
        report["restore_recovery"]=recover_interrupted_restores(settings.sqlite_path.parent)
        report["backup"]=backup_if_due()
    except Exception:
        log.exception("Automatic application backup failed; startup will continue.")
    try:
        report["recovery"]=recover_ingestion()
        report["keyword_backfill"]=backfill_keyword_index()
        db.optimize_fts()
    except Exception:
        log.exception("Startup storage maintenance was incomplete; retry after restart.")
    return report

# Do not run expensive backup/recovery/index maintenance during page startup.
# It is available from Settings and runs only after the user clicks the button.
recovered = st.session_state.get("maintenance_recovery", {})
if "conversation_id" not in st.session_state:st.session_state.conversation_id=uuid.uuid4().hex
if "messages" not in st.session_state:st.session_state.messages=[]
if "selected_docs" not in st.session_state:st.session_state.selected_docs=[]
if "last_result" not in st.session_state:st.session_state.last_result=None
if "last_prompt" not in st.session_state:st.session_state.last_prompt=None
if "last_scope_ids" not in st.session_state:st.session_state.last_scope_ids=[]
documents=db.list_documents()
conversations=db.list_conversations()
def doc_label(d):return f"{d['filename']} · {d.get('status','indexed')} · {d['document_id'][:6]}"

with st.sidebar:
    st.markdown("# 📚 DocuMind AI")
    st.caption("Evidence-first document intelligence · V3.4.3")
    if st.button("＋ New conversation",use_container_width=True):
        st.session_state.conversation_id=uuid.uuid4().hex;st.session_state.messages=[];st.session_state.last_result=None
        st.session_state.last_prompt=None;st.session_state.last_scope_ids=[];st.rerun()
    st.divider()
    st.subheader("Conversations")
    conv_search=st.text_input("Search conversations",placeholder="Find a chat…",label_visibility="collapsed")
    if conv_search:
        conversations=[c for c in conversations if conv_search.lower() in c.get("title","").lower()]
    if conversations:
        conv_map={f"{c['title'][:34]} · {c['conversation_id'][:6]}":c for c in conversations}
        current=next((label for label,c in conv_map.items() if c["conversation_id"]==st.session_state.conversation_id),None)
        chosen=st.selectbox("History",list(conv_map),index=list(conv_map).index(current) if current else None,
                            placeholder="Select a conversation…",label_visibility="collapsed",key="conversation_picker")
        if chosen is not None:
            record=conv_map[chosen]
            if record["conversation_id"]!=st.session_state.conversation_id:
                st.session_state.conversation_id=record["conversation_id"]
                st.session_state.messages=get_history(record["conversation_id"],limit=1000)
                try:st.session_state.selected_docs=json.loads(record.get("document_ids_json","[]"))
                except Exception:st.session_state.selected_docs=[]
                st.session_state.last_result=None;st.session_state.last_prompt=None;st.session_state.last_scope_ids=[];st.rerun()
        with st.expander("Manage current chat"):
            new_title=st.text_input("Rename conversation",value=next((c["title"] for c in conversations if c["conversation_id"]==st.session_state.conversation_id),""))
            if st.button("Save title"):
                rename_conversation(st.session_state.conversation_id,new_title);st.rerun()
            if st.button("Delete conversation"):
                delete_conversation(st.session_state.conversation_id);st.session_state.conversation_id=uuid.uuid4().hex
                st.session_state.messages=[];st.session_state.last_result=None;st.session_state.last_prompt=None
                st.session_state.last_scope_ids=[];st.rerun()
            conversation_id_for_export=st.session_state.conversation_id
            st.download_button("Export chat as JSON",
                lambda cid=conversation_id_for_export:json.dumps(export_conversation(cid),ensure_ascii=False,indent=2),
                file_name="documind_conversation.json",mime="application/json",use_container_width=True)
            st.download_button("Export as Markdown",lambda cid=conversation_id_for_export:export_conversation_markdown(cid),
                file_name="documind_conversation.md",mime="text/markdown",use_container_width=True)
            st.download_button("Export as PDF",lambda cid=conversation_id_for_export:export_conversation_pdf(cid),
                file_name="documind_conversation.pdf",mime="application/pdf",use_container_width=True)
    st.divider()
    st.subheader("Document library")
    uploads=st.file_uploader("Upload documents",type=["pdf","docx","txt","csv","xlsx","pptx"],accept_multiple_files=True)
    
    if uploads and st.button(
        "Process documents",
        type="primary",
        use_container_width=True
    ):
        total_files = len(uploads)
        successful = 0
        failed = 0
        skipped = 0

        progress = st.progress(0)
        status_text = st.empty()

        for i, file in enumerate(uploads, start=1):
            status_text.info(
                f"Processing document {i}/{total_files}: {file.name}"
            )

            try:
                payload = file.getvalue()

                if not payload:
                    failed += 1
                    st.error(f"{file.name}: The uploaded file is empty.")

                elif len(payload) > settings.max_upload_mb * 1024 * 1024:
                    skipped += 1
                    st.warning(
                        f"{file.name}: Exceeds the "
                        f"{settings.max_upload_mb} MB upload limit."
                    )

                else:
                    result = ingest_document(file.name, payload)

                    if result.get("status") == "indexed":
                        successful += 1
                        st.success(result.get(
                            "message",
                            f"{file.name} indexed successfully."
                        ))
                    else:
                        failed += 1
                        st.error(result.get(
                            "message",
                            f"{file.name}: Document indexing failed."
                        ))

            except Exception as exc:
                failed += 1
                log.exception(
                    "Document upload failed: %s",
                    file.name
                )
                st.error(f"{file.name}: {exc}")

            progress.progress(i / total_files)

        status_text.empty()

        st.subheader("Document processing summary")

        col1, col2, col3 = st.columns(3)

        col1.metric("Indexed", successful)
        col2.metric("Failed", failed)
        col3.metric("Skipped", skipped)

        if successful:
            st.success(
                f"Successfully indexed {successful} document(s)."
            )

        if failed or skipped:
            st.warning(
                "Some documents were not indexed. "
                "Check the messages above."
            )

        if successful:
            st.rerun()

    documents=db.list_documents()
    query=st.text_input("Search library",placeholder="Find a filename…")
    filter_col1,filter_col2=st.columns(2)
    file_types=sorted({Path(d["filename"]).suffix.lower().lstrip(".") for d in documents if Path(d["filename"]).suffix})
    selected_type=filter_col1.selectbox("File type",["All types"]+file_types,label_visibility="collapsed")
    statuses=sorted({str(d.get("status","unknown")) for d in documents})
    selected_status=filter_col2.selectbox("Processing status",["All statuses"]+statuses,label_visibility="collapsed")
    sort_mode=st.selectbox("Sort documents",["Newest first","Filename A–Z","Largest first","Status"],label_visibility="collapsed")
    if query:documents=[d for d in documents if query.lower() in d["filename"].lower()]
    if selected_type!="All types":documents=[d for d in documents if Path(d["filename"]).suffix.lower().lstrip(".")==selected_type]
    if selected_status!="All statuses":documents=[d for d in documents if d.get("status")==selected_status]
    if sort_mode=="Filename A–Z":documents.sort(key=lambda x:x["filename"].lower())
    elif sort_mode=="Largest first":documents.sort(key=lambda x:document_size_bytes(x),reverse=True)
    elif sort_mode=="Status":documents.sort(key=lambda x:x.get("status",""))
    else:documents.sort(key=lambda x:x.get("created_at",""),reverse=True)
    st.caption(f"{len(documents)} document(s)")
    # Keep the Q&A selector independent from the filename filter used for the visible library list.
    options = {doc_label(d): d["document_id"] for d in db.list_documents()}
    selection_key = f"library_selection_{st.session_state.conversation_id}"

    # Initialize or clean the widget state before creating the widget.
    if selection_key not in st.session_state:
        st.session_state[selection_key] = [
            label for label, document_id in options.items()
            if document_id in st.session_state.selected_docs
        ]
    else:
        st.session_state[selection_key] = [
            label for label in st.session_state[selection_key]
            if label in options
        ]

    selected = st.multiselect(
        "Documents used for Q&A",
        options=list(options.keys()),
        key=selection_key,
    )

    st.session_state.selected_docs = [
        options[label] for label in selected if label in options
    ]
    persisted_selection = (
        st.session_state.conversation_id,
        tuple(st.session_state.selected_docs),
    )
    if st.session_state.get("_persisted_doc_selection") != persisted_selection:
        set_conversation_documents(
            st.session_state.conversation_id,
            st.session_state.selected_docs,
        )
        st.session_state["_persisted_doc_selection"] = persisted_selection
    for d in documents:
        with st.expander(f"📄 {d['filename']} · {d.get('status','indexed')}"):
            source_path=Path(d["stored_path"])
            file_size=document_size_bytes(d)
            size_label=(f"{file_size/1024/1024:.2f} MB" if file_size>=1024*1024 else f"{file_size/1024:.1f} KB") if file_size else "Unavailable"
            st.caption(f"{d.get('page_count',0)} pages · {d.get('chunk_count',0)} passages · {size_label} · Added {str(d.get('created_at',''))[:10] or 'date unavailable'}")
            if d.get("error"):st.warning(d["error"])
            if d.get("pending_upload_path"):st.caption("A recoverable upload is waiting for retry.")
            path=Path(d["stored_path"])
            if path.exists():
                st.download_button("Download original",lambda p=str(path):Path(p).read_bytes(),file_name=d["filename"],mime="application/octet-stream",
                    key="download_"+d["document_id"],use_container_width=True)
            c1,c2=st.columns(2)
            if c1.button("Retry / re-index",key="retry_"+d["document_id"]):
                try:st.success(retry_failed_document(d["document_id"])["message"]);st.rerun()
                except Exception as exc:st.error(str(exc))
            if c2.button("Delete",key="delete_"+d["document_id"]):
                st.session_state["confirm_delete_"+d["document_id"]]=True
                st.rerun()
            if st.session_state.get("confirm_delete_"+d["document_id"],False):
                st.warning(f"Delete {d['filename']} and its indexed passages? This cannot be undone.")
                confirm_col,cancel_col=st.columns(2)
                if confirm_col.button("Confirm delete",key="confirm_delete_btn_"+d["document_id"],type="primary"):
                    try:
                        delete_document(d["document_id"])
                        st.session_state.pop("confirm_delete_"+d["document_id"],None)
                        st.rerun()
                    except Exception as exc:st.error(str(exc))
                if cancel_col.button("Cancel",key="cancel_delete_"+d["document_id"]):
                    st.session_state.pop("confirm_delete_"+d["document_id"],None)
                    st.rerun()
    st.divider()
    if st.button("Summarize conversation memory"):
        try:st.success("Conversation summary updated." if summarize_conversation(st.session_state.conversation_id,force=True) else "Not enough history to summarize.")
        except Exception as exc:st.error(str(exc))
st.markdown('<div class="hero"><div class="hero-kicker">DOCUMIND AI · V3.4.3</div><h1>Document intelligence, grounded in evidence.</h1><p>Search, compare and understand your files with hybrid retrieval, transparent citations and claim-level verification.</p></div>',unsafe_allow_html=True)
chat,dashboard,tools_tab,analytics,settings_tab=st.tabs(["✦ AI workspace","Overview","Document tools","Analytics","Settings"])
with dashboard:
    indexed=[d for d in db.list_documents() if d.get("status")=="indexed"]
    failed=[d for d in db.list_documents() if d.get("status")=="failed"]
    a,b,c,dcol=st.columns(4)
    a.metric("Indexed documents",len(indexed));b.metric("Total passages",sum(x.get("chunk_count",0) for x in indexed))
    c.metric("Conversations",len(db.list_conversations()));dcol.metric("Failed jobs",len(failed))
    left,right=st.columns([1.5,1])
    with left:
        st.subheader("Recent documents")
        for item in indexed[:8]:st.write(f"📄 **{item['filename']}** · {item['page_count']} pages · {item['chunk_count']} chunks")
    with right:
        st.subheader("Processing status")
        st.progress(len(indexed)/max(1,len(db.list_documents())))
        st.caption(f"{len(indexed)} indexed / {len(db.list_documents())} total")
        if failed:
            st.warning("Some documents need attention.")
            for item in failed:st.write(f"• {item['filename']}: {item.get('error','Unknown error')}")
with chat:
    st.subheader("Ask your documents")
    mode=st.radio("Search scope",["Entire library","Single document","Multiple documents"],horizontal=True)
    available=db.list_documents()
    indexed_docs=[d for d in available if d.get("status")=="indexed"]
    selected_ids=st.session_state.selected_docs
    if mode=="Single document":
        selected_one=st.selectbox("Choose one document",[d["document_id"] for d in indexed_docs],
            format_func=lambda x:next(d["filename"] for d in indexed_docs if d["document_id"]==x) if indexed_docs else "No documents",
            disabled=not indexed_docs)
        scope_ids=[selected_one] if indexed_docs else []
    elif mode=="Multiple documents":
        scope_ids=st.multiselect("Choose documents", [d["document_id"] for d in indexed_docs],
            default=[x for x in selected_ids if x in [d["document_id"] for d in indexed_docs]],
            format_func=lambda x:next(d["filename"] for d in indexed_docs if d["document_id"]==x))
    else:scope_ids=[]
    st.caption("Factual answers always retrieve document evidence. Chat history is context only.")
    stored=get_history(st.session_state.conversation_id,limit=1000)
    if not st.session_state.messages and stored:st.session_state.messages=stored
    for idx,msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"Evidence and citations ({len(msg['sources'])})"):
                    for source in msg["sources"]:
                        st.markdown(f"**{source.get('source')} · {source.get('source_location') or ('Page '+str(source.get('page')))}**")
                        st.caption(source.get("content","")[:1200])
    scope_valid=bool(indexed_docs) and (mode!="Multiple documents" or bool(scope_ids))
    prompt=st.chat_input("Ask a question about your documents…",disabled=not scope_valid)
    if prompt:
        st.session_state.messages.append({"role":"user","content":prompt,"sources":[]})
        st.session_state.last_prompt=prompt
        st.session_state.last_scope_ids=list(scope_ids)
        with st.chat_message("user"):st.markdown(prompt)
        with st.chat_message("assistant"):
            start=time.perf_counter()
            with st.spinner("Understanding query · searching · reranking · verifying claims…"):
                try:
                    result=run_rag(prompt,history=build_history(st.session_state.conversation_id,max_messages=20,max_tokens=settings.max_history_context_tokens),document_ids=scope_ids,thread_id=st.session_state.conversation_id)
                except Exception:
                    log.exception("RAG request failed for conversation %s",st.session_state.conversation_id)
                    result={"answer":"I couldn’t complete that request because the document assistant encountered an internal error. Please try again. If the problem continues, check the application logs.",
                            "sources":[],"status":"error","error":"The request failed unexpectedly.","latency":{}}
            elapsed=time.perf_counter()-start
            st.markdown(result["answer"])
            with st.expander("Copy answer"):
                st.code(result["answer"])
            st.download_button("Download answer",result["answer"],file_name="documind_answer.txt",mime="text/plain",key="answer_"+st.session_state.conversation_id)
            st.caption(f"Status: {result.get('status')} · {elapsed:.2f}s")
            if result.get("error"):st.warning(result["error"])
            if result.get("retrieval_errors") or result.get("reranker_error") or result.get("workflow_trace") or result.get("relevance_diagnostics"):
                with st.expander("Retrieval and workflow diagnostics"):
                    if result.get("retrieval_errors"):st.warning(result["retrieval_errors"])
                    if result.get("reranker_error"):st.caption("Reranker fallback: "+str(result["reranker_error"]))
                    if result.get("relevance_diagnostics"):st.json(result["relevance_diagnostics"])
                    if result.get("workflow_trace"):st.json(result["workflow_trace"])
            if result.get("verification",{}).get("valid"):
                st.success("Claim verification passed")
                with st.expander("Verified claims and citations"):
                    for claim in result.get("claims",[]):
                        st.markdown(f"**{claim.get('claim_id')}** — {claim.get('claim')}")
                        for citation in claim.get("citations",[]):
                            st.caption(f"{citation.get('document')} · {citation.get('location') or ('Page '+str(citation.get('page')))}")
            sources=result.get("sources",[])
            if sources:
                with st.expander(f"Retrieved evidence ({len(sources)})",expanded=True):
                    for source in sources:
                        st.markdown(f"**{source.get('source')} · {source.get('source_location') or ('Page '+str(source.get('page')))}**")
                        st.write(source.get("content","")[:1400])
            st.session_state.last_result={"question":prompt,"scope_ids":scope_ids,"elapsed":elapsed,
                "latency":result.get("latency",{}),"reranker_status":result.get("reranker_status"),
                "reranker_error":result.get("reranker_error"),"retrieval_errors":result.get("retrieval_errors",[]),
                "relevance_diagnostics":result.get("relevance_diagnostics",{}),"sources":sources}
        st.session_state.messages.append({"role":"assistant","content":result["answer"],"sources":sources})
        save_turn(st.session_state.conversation_id,prompt,result["answer"],sources,scope_ids)
        st.rerun()
    if st.session_state.messages:
        last_user=st.session_state.get("last_prompt")
        if last_user and st.button("Regenerate last answer"):
            with st.spinner("Regenerating and re-verifying…"):
                try:
                    result=run_rag(last_user,history=build_history(st.session_state.conversation_id,max_messages=20,max_tokens=settings.max_history_context_tokens)[:-2],
                                   document_ids=st.session_state.get("last_scope_ids",[]),thread_id=st.session_state.conversation_id)
                except Exception:
                    log.exception("RAG regeneration failed for conversation %s",st.session_state.conversation_id)
                    st.error("Regeneration failed. Check the application logs and try again.")
                    result=None
            if result is None:
                st.stop()
            if st.session_state.messages and st.session_state.messages[-1]["role"]=="assistant":
                st.session_state.messages[-1]={"role":"assistant","content":result["answer"],"sources":result.get("sources",[])}
            update_last_assistant_message(st.session_state.conversation_id,result["answer"],result.get("sources",[]))
            st.rerun()
with tools_tab:
    st.subheader("Summarization and comparison")
    all_docs=db.list_documents();indexed=[x for x in all_docs if x.get("status")=="indexed"]
    names={x["document_id"]:x for x in indexed}
    chosen=st.multiselect("Select documents",list(names),format_func=lambda x:names[x]["filename"])
    current_comparison_selection=tuple(chosen)
    if st.session_state.get("_comparison_selection")!=current_comparison_selection:
        st.session_state["last_comparison_result"]=None
    if chosen:
        first=names[chosen[0]]
        sum_mode=st.selectbox("Summary type",["detailed","executive","key_points","dates","definitions","tables"])
        page_cols=st.columns(2)
        pstart=page_cols[0].number_input("Start page / sheet",min_value=1,value=1,step=1)
        pend=page_cols[1].number_input("End page / sheet",min_value=1,value=max(1,first["page_count"]),step=1)
        if st.button("Generate summary",key="summary"):
            with st.spinner("Hierarchical summarization…"):
                summary_result=summarize_document(first["stored_path"],page_start=int(pstart),page_end=int(pend),mode=sum_mode)
                st.markdown(summary_result)
                st.download_button("Download summary",summary_result,file_name=f"{Path(first['filename']).stem}_summary.md",
                    mime="text/markdown",key="summary_download")
        if st.button("Generate section / page-wise summary"):
            with st.spinner("Summarizing sections…"):st.markdown(summarize_sections(first["stored_path"]))
        st.divider()
        st.subheader("Source viewer")
        source_path=Path(first["stored_path"])
        if not source_path.exists():
            st.error("The original source file is missing from storage. Retry document recovery from Settings.")
            source_pages=[]
        else:
            try:
                source_pages=_cached_document_pages(str(source_path),source_path.stat().st_mtime_ns,first["filename"])
            except Exception as exc:
                source_pages=[]
                st.error(f"Could not load the source document: {exc}")
        if source_pages:
            page_choice=st.selectbox("Choose page / sheet",range(1,len(source_pages)+1))
            if first["filename"].lower().endswith(".pdf"):
                try:
                    page_image=_cached_pdf_page(str(source_path),source_path.stat().st_mtime_ns,int(page_choice))
                    st.image(page_image,caption=f"{first['filename']} · Page {page_choice}",use_container_width=True)
                except Exception as exc:st.info(f"PDF page preview unavailable: {exc}")
            selected_page=source_pages[page_choice-1]
            page_text=selected_page["text"]
            if selected_page.get("ocr_used"):
                confidence=selected_page.get("ocr_confidence")
                if selected_page.get("ocr_low_confidence"):
                    st.warning(f"OCR confidence is low on this page ({confidence}%). Review the original page before relying on extracted values.")
                else:
                    st.caption(f"OCR used · confidence {confidence if confidence is not None else 'unavailable'}%")
            evidence=[x.get("content","") for x in (st.session_state.last_result or {}).get("sources",[])
                      if x.get("source")==first["filename"] and int(x.get("page",0))==int(page_choice) and x.get("content")]
            highlighted=page_text
            for passage in evidence:
                needle=passage[:240].strip()
                if needle and needle in highlighted:
                    highlighted=highlighted.replace(needle,"<mark>"+needle+"</mark>",1)
            import html
            if highlighted!=page_text:
                safe=html.escape(page_text)
                for passage in evidence:
                    needle=passage[:240].strip()
                    escaped=html.escape(needle)
                    if escaped and escaped in safe:safe=safe.replace(escaped,"<mark>"+escaped+"</mark>",1)
                st.markdown('<div style="max-height:360px;overflow:auto;border:1px solid #ddd;border-radius:8px;padding:12px;white-space:pre-wrap">'+safe+'</div>',unsafe_allow_html=True)
            else:st.text_area("Extracted source text",page_text,height=300)
            source_file_path=str(source_path)
            st.download_button("Download source file",lambda p=source_file_path:Path(p).read_bytes(),file_name=first["filename"])
        if len(chosen)>=2 and st.button("Compare selected documents"):
            with st.spinner("Comparing document changes…"):
                comparison_result=compare_documents([names[x] for x in chosen])
                st.session_state["last_comparison_result"]=comparison_result
                st.session_state["_comparison_selection"]=current_comparison_selection
                st.markdown(comparison_result)
        if st.session_state.get("last_comparison_result"):
            st.download_button("Download comparison report",st.session_state["last_comparison_result"],
                file_name="documind_comparison.md",mime="text/markdown",key="comparison_export")
    else:st.info("Select one document to summarize or two or more to compare.")
with analytics:
    st.subheader("RAG evaluation and performance")
    if st.session_state.last_result:
        st.caption("Most recent answer latency")
        st.json(st.session_state.last_result.get("latency",{}))
        st.caption("Reranker: "+str(st.session_state.last_result.get("reranker_status","unknown")))
        if st.session_state.last_result.get("reranker_error"):st.warning(st.session_state.last_result["reranker_error"])
        if st.session_state.last_result.get("retrieval_errors"):st.warning(st.session_state.last_result["retrieval_errors"])
    st.write("Deterministic metrics are available for labelled evaluation datasets. Add expected relevant chunk IDs before treating these as benchmark results.")
    q1,q2=st.columns(2)
    retrieved=q1.text_input("Retrieved chunk IDs (comma-separated)",key="eval_retrieved")
    relevant=q2.text_input("Relevant chunk IDs (comma-separated)",key="eval_relevant")
    rids=[x.strip() for x in retrieved.split(",") if x.strip()];eids=[x.strip() for x in relevant.split(",") if x.strip()]
    if st.button("Calculate retrieval metrics"):
        st.json({"precision_at_k":precision_at_k(rids,eids,settings.retrieval_top_k),
                 "recall_at_k":retrieval_recall_at_k(rids,eids,settings.retrieval_top_k),
                 "mrr":mean_reciprocal_rank(rids,eids),
                 "ndcg_at_k":ndcg_at_k(rids,{x:1 for x in eids},settings.retrieval_top_k),
                 "method":"human-labelled deterministic retrieval metrics"})
    st.caption("Threshold calibration requires a labelled validation set. Enter score:label pairs, where label is 1 for relevant and 0 for irrelevant.")
    labelled=st.text_area("Labelled reranker scores",placeholder="0.91:1, 0.72:1, 0.24:0, 0.08:0")
    if st.button("Calibrate relevance threshold"):
        try:
            samples=[]
            for pair in labelled.split(","):
                score,label=pair.strip().split(":")
                samples.append((float(score),bool(int(label))))
            calibrated=calibrate_threshold(samples)
            st.json(calibrated)
            st.info(f"Suggested threshold: {calibrated['threshold']:.4f}. Validate on a held-out set before updating RERANK_RELEVANCE_THRESHOLD.")
        except Exception as exc:st.error(f"Could not calibrate threshold: {exc}")
with settings_tab:
    st.subheader("Storage maintenance")
    st.caption(
        "Run backup checks, interrupted-restore recovery, ingestion recovery, "
        "keyword-index backfill and SQLite optimization on demand."
    )
    if st.button("Run storage maintenance", type="primary", use_container_width=True):
        with st.spinner("Running storage maintenance. This may take a while..."):
            try:
                maintenance_report = _process_startup_maintenance()
                st.session_state["maintenance_recovery"] = maintenance_report.get("recovery") or {}
                st.success("Storage maintenance finished. Review the report below.")
                st.json(maintenance_report)
            except Exception as exc:
                log.exception("Manual storage maintenance failed.")
                st.error(f"Storage maintenance failed: {exc}")

    if st.session_state.get("maintenance_recovery"):
        recovered = st.session_state["maintenance_recovery"]

    st.divider()
    st.subheader("Application health")
    status=health_check()
    st.json(status)
    st.caption("Local SQLite, ChromaDB, dependency, path and OCR checks are separate from external Gemini connectivity.")
    health_col1,health_col2=st.columns(2)
    if health_col1.button("Run deeper local component checks",use_container_width=True):
        with st.spinner("Checking the local embedding model…"):
            st.session_state["deep_health_result"]=health_check(deep_components=True)
    if health_col2.button("Test live Gemini connection",use_container_width=True):
        with st.spinner("Sending a minimal diagnostic request to Gemini…"):
            st.session_state["gemini_health_result"]=check_gemini_connectivity()
    if st.session_state.get("deep_health_result"):
        st.subheader("Deeper local component diagnostics")
        st.json(st.session_state["deep_health_result"])
    if st.session_state.get("gemini_health_result"):
        st.subheader("Live Gemini diagnostic")
        st.json(st.session_state["gemini_health_result"])
    if recovered:
        st.caption(f"Startup recovery: {recovered.get('pending_cleanup_count',0)} cleanup job(s) still pending.")
        if recovered.get("pending_cleanup_jobs"):
            with st.expander("Pending recovery operations"):
                st.json(recovered["pending_cleanup_jobs"])
    if st.button("Retry pending storage cleanup"):
        from src.services import retry_cleanup_jobs,recover_document_deletions,reconcile_storage
        try:
            completed=retry_cleanup_jobs()
            deleted=recover_document_deletions()
            storage=reconcile_storage()
            st.success(f"Completed {len(completed)} cleanup job(s); recovered {len(deleted)} deletion(s).")
            st.json(storage)
        except Exception as exc:
            st.error(str(exc))
    st.subheader("Runtime settings")
    st.write({"Gemini model":settings.gemini_model,"Embedding model":settings.hf_embedding_model,
              "Cross encoder":settings.reranker_model,"Candidate pool":settings.candidate_pool,
              "Reranker candidate count":settings.reranker_candidate_count,"Keyword phrase search":settings.keyword_phrase_search,
              "Final top-k":settings.retrieval_top_k,"OCR enabled":settings.ocr_enabled})
    if st.button("Create full application backup"):
        import io,zipfile
        from src.database.backup import backup_application
        try:
            backup=backup_application()
            buffer=io.BytesIO()
            with zipfile.ZipFile(buffer,"w",zipfile.ZIP_DEFLATED) as archive:
                for item in backup["directory"].rglob("*"):
                    if item.is_file():archive.write(item,item.relative_to(backup["directory"]))
            st.success("SQLite and ChromaDB backup created.")
            st.download_button("Download full application backup",buffer.getvalue(),
                file_name=backup["directory"].name+".zip",mime="application/zip")
            st.caption("For multi-process deployments, stop all writers before taking a backup.")
        except Exception as exc:st.error(str(exc))
