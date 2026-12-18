import sys
import re
import uuid
from pathlib import Path
import streamlit as st
from langchain_core.messages import HumanMessage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from modules.embedder import add_documents, get_indexed_sources
from modules.loader import SUPPORTED_EXTENSIONS, load_file, load_folder
from modules.rag_chain import build_memory_rag_chain
from modules.memory import clear_session_history
from modules.hybrid_retriever import HybridRetriever
from modules.cross_encoder_reranker import CrossEncoderReranker
from modules.splitter import split_documents
from modules.utils import get_api_key, load_config, provider_ready


@st.cache_resource(show_spinner=False)
def get_cross_encoder(model_name):
    return CrossEncoderReranker(model_name)


st.set_page_config(page_title="Employee Knowledge Assistant", page_icon="📚", layout="wide")
st.title("📚 Employee Knowledge Assistant")
st.caption("Ask questions about the local employee handbook and policies. Answers include source citations.")

saved_provider = load_config().get("llm_provider", "openai").lower()
if "chat_sessions" not in st.session_state:
    # Keep an existing single-chat session when upgrading from the earlier UI.
    old_messages = st.session_state.get("messages", [])
    old_memory_id = st.session_state.get("memory_session_id", str(uuid.uuid4()))
    first_question = next((m["content"] for m in old_messages if m.get("role") == "user"), "")
    old_title = first_question[:36] + ("…" if len(first_question) > 36 else "") if first_question else "New chat"
    st.session_state.chat_sessions = {
        old_memory_id: {"title": old_title, "messages": old_messages, "memory_session_id": old_memory_id, "provider": saved_provider}
    }
else:
    for chat in st.session_state.chat_sessions.values():
        chat.setdefault("provider", saved_provider)
if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = next(
        (chat_id for chat_id, chat in st.session_state.chat_sessions.items() if chat["provider"] == saved_provider),
        "",
    )
if "indexed_sources" not in st.session_state:
    st.session_state.indexed_sources = set()
if "upload_widget_version" not in st.session_state:
    st.session_state.upload_widget_version = 0
if "last_index_feedback" not in st.session_state:
    st.session_state.last_index_feedback = []
if "last_upload_selection" not in st.session_state:
    st.session_state.last_upload_selection = None
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "is_answering" not in st.session_state:
    st.session_state.is_answering = False


def queue_question():
    st.session_state.pending_question = st.session_state.get("chat_question_input")
    st.session_state.is_answering = True

with st.sidebar:
    st.markdown("""
    <style>
    [data-testid="stSidebar"] .st-key-new_chat button,
    [data-testid="stSidebar"] div[class*="st-key-recent_"] button {
        display: flex !important;
        justify-content: flex-start !important;
        text-align: left !important;
        border-color: transparent !important;
        background: transparent;
        box-shadow: none;
        padding: 0.5rem 0.7rem;
        border-radius: 0.55rem;
    }
    [data-testid="stSidebar"] .st-key-new_chat button [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] div[class*="st-key-recent_"] button [data-testid="stMarkdownContainer"] {
        display: block !important;
        width: 100%;
        text-align: left !important;
    }
    [data-testid="stSidebar"] div[class*="st-key-recent_"] button > div {
        display: flex !important;
        width: 100%;
        justify-content: flex-start !important;
        text-align: left !important;
    }
    [data-testid="stSidebar"] .st-key-new_chat button p,
    [data-testid="stSidebar"] div[class*="st-key-recent_"] button p {
        width: 100%;
        text-align: left !important;
        margin: 0;
    }
    [data-testid="stSidebar"] .st-key-new_chat button:hover,
    [data-testid="stSidebar"] div[class*="st-key-recent_"] button:hover {
        background: rgba(128, 128, 128, 0.12) !important;
    }
    [data-testid="stSidebar"] div[class*="st-key-recent_active_"] button {
        background: rgba(128, 128, 128, 0.14) !important;
        font-weight: 600;
    }
    [data-testid="stSidebar"] .st-key-new_chat button {
        background: rgba(128, 128, 128, 0.12) !important;
        border: 1px solid rgba(128, 128, 128, 0.18) !important;
        font-weight: 700 !important;
    }
    [data-testid="stSidebar"] .st-key-new_chat button > div {
        display: flex;
        width: 100%;
        justify-content: flex-start !important;
    }
    [data-testid="stSidebar"] .st-key-new_chat button [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] .st-key-new_chat button p {
        text-align: left !important;
        font-weight: 700 !important;
    }
    [data-testid="stSidebar"] .st-key-new_chat button:hover {
        background: rgba(128, 128, 128, 0.2) !important;
    }
    </style>
    """, unsafe_allow_html=True)

    if st.button("✏️  New chat", use_container_width=True, key="new_chat", disabled=st.session_state.is_answering):
        st.session_state.last_index_feedback = []
        chat_id = str(uuid.uuid4())
        st.session_state.chat_sessions[chat_id] = {
            "title": "New chat", "messages": [], "memory_session_id": chat_id, "provider": load_config().get("llm_provider", "openai")
        }
        st.session_state.active_chat_id = chat_id
        st.rerun()

    config = load_config()
    provider_options = ["openai", "gemini"]
    configured_provider = config.get("llm_provider", "openai").lower()
    if configured_provider not in provider_options:
        # Move unsupported saved provider settings to OpenAI.
        configured_provider = "openai"
        config["llm_provider"] = configured_provider
        import json
        (PROJECT_ROOT / "config" / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    st.markdown("### Provider")
    provider = st.selectbox("Provider", provider_options, index=provider_options.index(configured_provider), format_func=str.title, label_visibility="collapsed", disabled=st.session_state.is_answering)
    if provider != config.get("llm_provider", "openai"):
        st.session_state.last_index_feedback = []
        config["llm_provider"] = provider
        import json
        (PROJECT_ROOT / "config" / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        chat_id = str(uuid.uuid4())
        st.session_state.chat_sessions[chat_id] = {
            "title": "New chat", "messages": [], "memory_session_id": chat_id, "provider": provider
        }
        st.session_state.active_chat_id = chat_id
        st.rerun()
    st.markdown("### Add documents")
    uploaded = st.file_uploader(
        "Add documents",
        type=[ext[1:] for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
        label_visibility="collapsed",
        disabled=st.session_state.is_answering,
        key=f"uploaded_docs_{st.session_state.upload_widget_version}",
    )
    current_upload_selection = tuple((item.name, item.size) for item in (uploaded or []))
    previous_upload_selection = st.session_state.last_upload_selection
    if previous_upload_selection is not None and current_upload_selection != previous_upload_selection:
        st.session_state.last_index_feedback = []
    st.session_state.last_upload_selection = current_upload_selection

    if st.button("Index documents", type="primary", use_container_width=True, disabled=st.session_state.is_answering):
        st.session_state.last_index_feedback = []
        if not provider_ready(provider):
            key_name = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
            st.error(f"Add {key_name} to the project .env file first.")
        else:
            upload_dir = PROJECT_ROOT / "data" / "uploaded_docs"
            upload_dir.mkdir(parents=True, exist_ok=True)
            try:
                indexed_sources = get_indexed_sources()
                new_docs = []
                new_sources = set()
                for item in uploaded or []:
                    safe_name = Path(item.name).name
                    if safe_name in indexed_sources:
                        continue
                    file_path = upload_dir / safe_name
                    file_path.write_bytes(item.getvalue())
                    loaded_docs = load_file(file_path)
                    if loaded_docs:
                        new_docs.extend(loaded_docs)
                        new_sources.add(safe_name)
                if not new_docs and not (uploaded or []):
                    st.warning("Add at least one supported document.")
                else:
                    config = load_config()
                    chunks = split_documents(new_docs, config["chunk_size"], config["chunk_overlap"])
                    chunk_counts = {}
                    for chunk in chunks:
                        source = chunk.metadata.get("source", "")
                        chunk_counts[source] = chunk_counts.get(source, 0) + 1
                    feedback_by_name = {}
                    for item in uploaded or []:
                        name = Path(item.name).name
                        if name in indexed_sources:
                            feedback_by_name[name] = "Already indexed and Skipped"
                        elif chunk_counts.get(name):
                            feedback_by_name[name] = f"Indexed {chunk_counts[name]} chunks"
                        else:
                            feedback_by_name[name] = "No text found to index"

                    if chunks:
                        with st.spinner(f"Embedding {len(chunks)} chunks…"):
                            add_documents(chunks)
                        st.session_state.last_index_feedback = [
                            (Path(item.name).name, feedback_by_name[Path(item.name).name])
                            for item in (uploaded or [])
                            if Path(item.name).name in feedback_by_name
                        ]
                        st.session_state.indexed_sources = indexed_sources | new_sources
                        st.session_state.upload_widget_version += 1
                        st.session_state.last_upload_selection = ()
                        st.rerun()
                    elif uploaded:
                        st.session_state.last_index_feedback = [
                            (Path(item.name).name, feedback_by_name[Path(item.name).name])
                            for item in uploaded
                        ]
                        st.info("Please upload new documents.")
            except Exception as exc:
                st.error(f"Could not index documents. Check that the selected provider is available and configured: {exc}")

    for filename, status_text in st.session_state.last_index_feedback:
        st.markdown(f"**{filename}**")
        st.caption(status_text)

    recent_chats = [
        (chat_id, chat)
        for chat_id, chat in reversed(list(st.session_state.chat_sessions.items()))
        if chat["messages"] and chat.get("provider") == configured_provider
    ]
    if recent_chats:
        st.markdown("**Recent chat**")
        for chat_id, chat in recent_chats:
            is_active = chat_id == st.session_state.active_chat_id
            prefix = "● " if is_active else ""
            label = prefix + chat["title"]
            widget_key = f"recent_active_{chat_id}" if is_active else f"recent_{chat_id}"
            if st.button(label, key=widget_key, use_container_width=True, disabled=st.session_state.is_answering):
                st.session_state.last_index_feedback = []
                st.session_state.active_chat_id = chat_id
                st.rerun()

    current_chat = st.session_state.chat_sessions[st.session_state.active_chat_id]
    if current_chat["messages"]:
        if st.button("Clear conversation", use_container_width=True, disabled=st.session_state.is_answering):
            st.session_state.last_index_feedback = []
            current_chat["messages"] = []
            current_chat["title"] = "New chat"
            clear_session_history(current_chat["memory_session_id"])
            st.rerun()

current_chat = st.session_state.chat_sessions[st.session_state.active_chat_id]
messages = current_chat["messages"]
memory_session_id = current_chat["memory_session_id"]
active_provider = load_config().get("llm_provider", "openai").lower()

for message in messages:
    with st.chat_message(message["role"]):
        display_content = re.sub(r"\s*\[Source \d+\]", "", str(message["content"]))
        st.markdown(display_content)
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.caption(source)

submitted_question = st.chat_input(
    "Ask about leave, travel, benefits, or company policies…",
    key="chat_question_input",
    on_submit=queue_question,
    disabled=st.session_state.is_answering or not provider_ready(active_provider),
)
question = st.session_state.pending_question or submitted_question
if question:
    st.session_state.last_index_feedback = []
    if current_chat["title"] == "New chat":
        current_chat["title"] = question.strip()[:36] + ("…" if len(question.strip()) > 36 else "")
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    try:
        source_filenames = []
        with st.chat_message("assistant"):
            with st.spinner("Retrieving documents and drafting an answer…"):
                config = load_config()
                indexed_sources = get_indexed_sources()
                corpus = load_folder(PROJECT_ROOT / "data" / "uploaded_docs")
                corpus = [doc for doc in corpus if doc.metadata.get("source", "") in indexed_sources]
                chunks = split_documents(corpus, config["chunk_size"], config["chunk_overlap"])
                retriever = HybridRetriever(chunks, candidate_k=config["candidate_k"])
                reranker = get_cross_encoder(config["cross_encoder_model"])

                class RetrieveAndRerank:
                    def retrieve(self, query):
                        candidates = retriever.retrieve(query)
                        return reranker.rerank(query, candidates, top_k=config["top_k"])

                chain = build_memory_rag_chain(RetrieveAndRerank())
                result = chain.invoke(
                    {"messages": [HumanMessage(content=question)]},
                    config={"configurable": {"thread_id": memory_session_id}},
                )
            response = str(result["messages"][-1].content)
            sources = result.get("sources", [])
            st.markdown(response)
            source_filenames = list(dict.fromkeys(
                doc.metadata.get("source", "Unknown") for doc in sources
            ))
            if source_filenames:
                with st.expander("Retrieved sources"):
                    for source in source_filenames:
                        st.caption(source)
        messages.append({"role": "assistant", "content": response, "sources": source_filenames})
        st.session_state.pending_question = None
        st.session_state.is_answering = False
        st.rerun()
    except Exception as exc:
        st.session_state.pending_question = None
        st.session_state.is_answering = False
        st.error(f"I couldn't complete that request: {exc}")
        st.rerun()

