import streamlit as st
import requests
import base64
st.set_page_config(page_title="Multimodal RAG Assistant", layout="centered")
st.markdown(
    """
    <style>
        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        .stDeployButton{
            display: none !important;
        }
        .sticky-header {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            z-index: 999;
            background-color: #0e1117; /* Matches Streamlit dark theme */
            border-bottom: 1px solid #262730;
            padding: 12px 24px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }
        .sticky-header-title {
            font-size: 1.15rem;
            font-weight: 600;
            color: #ffffff;
            margin: 0;
            letter-spacing: -0.01em;
            white-space: nowrap;
        }
        .sticky-header-badge {
            font-size: 0.72rem;
            font-weight: 500;
            color: #60a5fa;
            background-color: rgba(96, 165, 250, 0.12);
            border: 1px solid rgba(96, 165, 250, 0.3);
            padding: 2px 8px;
            border-radius: 999px;
            margin-left: 10px;
            white-space: nowrap;
        }
        .sticky-header-sub {
            font-size: 0.8rem;
            color: #9ca3af;
            margin: 0;
            white-space: nowrap;
        }
        @media (max-width: 640px){
          .sticky-header-sub {
             display: none;
          }
        }
        /* Push chat messages down slightly so the first message isn't hidden behind the fixed header */
        .block-container {
            padding-top: 4.5rem !important;
        }
    </style>

    <div class="sticky-header">
        <div style="display: flex; align-items: center;">
            <span class="sticky-header-title">DoCU Assistant</span>
            <span class="sticky-header-badge">Multimodal RAG</span>
        </div>
        <span class="sticky-header-sub">Text · Tables · Vision</span>
    </div>
    """,
    unsafe_allow_html=True,
)
BACKEND_BASE = "http://localhost:8000"
API_URL = f"{BACKEND_BASE}/chat"
VISUAL_KEYWORDS = ("image", "figure", "diagram", "chart", "plot", "picture", "visual", "architecture", "show")

if "messages" not in st.session_state:
    st.session_state.messages = []

def is_visual_query(query:str) -> bool:
    q = query.lower()
    return any(word in q for word in VISUAL_KEYWORDS)

def fetch_indexed_documents() -> list[str]:
    try:
        res = requests.get(f"{BACKEND_BASE}/documents", timeout=10)
        res.raise_for_status()
        return res.json().get("documents", [])
    except requests.exceptions.RequestException:
        return []

def render_sources(sources: list[dict], show_inline_image:bool=False):
    if not sources:
        return 

    if show_inline_image:
        for idx, src in enumerate(sources, start=1):
            if src.get("raw_image_b64"):
                image_bytes = base64.b64decode(src["raw_image_b64"])
                st.image(image_bytes, caption=f"Figure from {src.get('source', 'document')} (Source {idx})",
                    use_container_width=True)

    with st.expander("View retrieved multimodal context"):
        for idx, src in enumerate(sources, start=1):
            badges = ["Text"]
            if src.get("has_table"):
                badges.append("Table")
            if src.get("has_image"):
                badges.append("Image")
            page_num = src.get("page_number", -1)
            page_label = f"Page {page_num}," if page_num and page_num > 0 else ""

            st.markdown(
                f"**Source {idx}:** `{src.get('source', 'unknown')}`"
                f"({page_label}Chunk #{src.get('chunk_index', -1)}) - **Modallities:**{', '.join(badges)}"
                )
            if src.get("raw_table_html"):
                st.markdown(src["raw_table_html"], unsafe_allow_html=True)

            if src.get("raw_image_b64") and not show_inline_image:
                image_bytes = base64.b64decode(src["raw_image_b64"])
                st.image(image_bytes, caption=f"Retrieved Visual from {src.get('source', 'document')}",
                    use_container_width=True)

            if idx < len(sources):
                st.divider()

with st.expander("Knowledge Base and Upload Pdf", expanded=False):
    indexed_docs = fetch_indexed_documents()
    if indexed_docs:
        st.caption(f"**Indexed PDFs:** {', '.join(indexed_docs)}")
    else:
        st.caption("**Indexed PDFs:** None yet - upload a PDF below to start.")
    uploaded_file = st.file_uploader("Add a PDF to the knowledge base", type=["pdf"]) 
    if uploaded_file is not None:
        if st.button("Process & Index Document", type="primary", use_container_width=True):
            with st.spinner(f"Extracting text, tables and figures from {uploaded_file.name}...."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                    res = requests.post(f"{BACKEND_BASE}/upload", files=files, timeout=600)
                    res.raise_for_status()
                    st.success(res.json().get("message", "Document indexed!"))
                    st.rerun()
                except requests.exceptions.RequestException as e:
                    st.error(f"Upload failed: {e}")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear Chat",key="clear_chat_btn", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    with col2:
        if st.button("Clear Chat", key="reset_kb_btn",use_container_width=True):
            try:
                requests.delete(f"{BACKEND_BASE}/reset", timeout=30)
                st.session_state.messages = []
                st.success("All indexed documents cleared.")
                st.rerun()
            except requests.exceptions.RequestException as e:
                st.error(f"Reset failed: {e}")

for msg in st.session_state.messages:
    with st.chat_message(msg['role']):
        st.markdown(msg['content'])
        if msg["role"] == "assistant" and msg.get("sources"):
            render_sources(msg['sources'], show_inline_image=msg.get("show_inline_image", False))

if prompt := st.chat_input("Ask a question aboutt the text, tables or figures ..."):
    prior_history = [
    {"role": m["role"], "content": m["content"]}
    for m in st.session_state.messages[-6:]
    ]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with  st.chat_message("user"):
        st.markdown(prompt)

    trigger_inline = is_visual_query(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving multimodal context and generating answer...."):
            try:
                response = requests.post(API_URL, json={"question": prompt, "history": prior_history},timeout=200)
                response.raise_for_status()
                data = response.json()
                answer = data.get("answer", "No answer returned.")
                sources = data.get("sources", [])
                rewritten = data.get("rewritten_query", prompt)
                if rewritten.strip().lower() != prompt.strip().lower():
                    st.caption(f"*Searched for:* {rewritten}")

                st.markdown(answer)
                render_sources(sources, show_inline_image=trigger_inline)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "show_inline_image": trigger_inline,
                    "rewritten_query": rewritten
                    })
            except requests.exceptions.RequestException as e:
                st.error(f"Backend error: {e}")

