
# Streamlit web interface for the RAG chatbot
import os
import streamlit as st
from rag_chain import build_rag_chain, ask

# Configure the web application display settings
st.set_page_config(
    page_title="RAG Knowledge Chatbot",
    page_icon="🧠",
    layout="centered"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
}

.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
}

.chat-bubble-user {
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white;
    padding: 12px 16px;
    border-radius: 18px 18px 4px 18px;
    margin: 6px 0;
    max-width: 80%;
    float: right;
    clear: both;
    box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
}

.chat-bubble-bot {
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.15);
    color: #e2e8f0;
    padding: 12px 16px;
    border-radius: 18px 18px 18px 4px;
    margin: 6px 0;
    max-width: 85%;
    float: left;
    clear: both;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
}

.source-tag {
    display: inline-block;
    background: rgba(102, 126, 234, 0.25);
    border: 1px solid rgba(102, 126, 234, 0.5);
    color: #a8b8f8;
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 12px;
    margin: 2px 3px;
}

.header-container {
    text-align: center;
    padding: 20px 0 10px 0;
}

.clearfix::after {
    content: "";
    display: table;
    clear: both;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="header-container">
    <h1 style="color: white; font-size: 2.2rem; font-weight: 700; margin-bottom: 4px;">
        🧠 RAG Knowledge Chatbot
    </h1>
    <p style="color: #a0aec0; font-size: 0.95rem;">
        Ask anything — powered by your documents + AI
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()

# Manage settings, files, and sample questions in the sidebar
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    show_sources = st.toggle("Show source documents", value=True)
    show_chunks = st.toggle("Show retrieved chunks", value=False)
    
    st.divider()
    
    st.markdown("### 📁 Upload New Documents")
    uploaded_files = st.file_uploader(
        "Upload .txt or .pdf files",
        accept_multiple_files=True,
        type=["txt", "pdf"]
    )
    
    if uploaded_files:
        for uf in uploaded_files:
            save_path = os.path.join("docs", uf.name)
            with open(save_path, "wb") as f:
                f.write(uf.read())
        st.success(f"✅ {len(uploaded_files)} file(s) uploaded to docs/")
        
        if st.button("🔄 Re-index Documents", type="primary"):
            with st.spinner("Indexing..."):
                os.system("python ingest.py")
            st.success("Index rebuilt! Reload the page.")
            st.cache_resource.clear()
    
    st.divider()
    st.markdown("### 📌 Sample Questions")
    sample_qs = [
        "What is the fee for B.Tech?",
        "Tell me about hostel facilities",
        "What is machine learning?",
        "What is Docker?",
        "How do I apply for a scholarship?",
    ]
    for q in sample_qs:
        if st.button(q, use_container_width=True):
            st.session_state["prefill"] = q

# Load and cache the RAG knowledge models
@st.cache_resource(show_spinner="🔗 Loading knowledge base...")
def get_chain():
    try:
        return build_rag_chain()  # returns (chain, retriever) tuple
    except FileNotFoundError as e:
        st.session_state["chain_error"] = str(e)
        return None

chain = get_chain()

if chain is None:
    err = st.session_state.get("chain_error", "Vector store not found.")
    st.error(
        f"⚠️ {err}\n\n"
        "Please run `python ingest.py` in your terminal first to index your documents."
    )
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat sessions and saved messages
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(
            f'<div class="clearfix"><div class="chat-bubble-user">{msg["content"]}</div></div>',
            unsafe_allow_html=True
        )
    else:
        bot_html = f'<div class="clearfix"><div class="chat-bubble-bot">{msg["content"]}'
        if show_sources and msg.get("sources"):
            bot_html += "<br><br><small>📚 Sources: "
            bot_html += "".join(f'<span class="source-tag">{s}</span>' for s in msg["sources"])
            bot_html += "</small>"
        bot_html += "</div></div>"
        st.markdown(bot_html, unsafe_allow_html=True)
        
        if show_chunks and msg.get("chunks"):
            with st.expander("🔍 Retrieved Chunks"):
                for i, chunk in enumerate(msg["chunks"], 1):
                    st.markdown(f"**Chunk {i}** *(from {os.path.basename(chunk.metadata.get('source', 'unknown'))})*")
                    st.text(chunk.page_content[:400] + ("..." if len(chunk.page_content) > 400 else ""))
                    st.divider()

# Wait for and process new user input
prefill = st.session_state.pop("prefill", "")

user_input = st.chat_input(
    placeholder="Ask me anything about your documents...",
)

if prefill and not user_input:
    user_input = prefill

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.markdown(
        f'<div class="clearfix"><div class="chat-bubble-user">{user_input}</div></div>',
        unsafe_allow_html=True
    )
    
    with st.spinner("🤔 Thinking..."):
        response = ask(chain, user_input)
    
    answer = response["answer"]
    sources = response["sources"]
    source_docs = response["source_docs"]
    
    st.session_state.messages.append({
        "role": "bot",
        "content": answer,
        "sources": sources,
        "chunks": source_docs
    })
    
    bot_html = f'<div class="clearfix"><div class="chat-bubble-bot">{answer}'
    if show_sources and sources:
        bot_html += "<br><br><small>📚 Sources: "
        bot_html += "".join(f'<span class="source-tag">{s}</span>' for s in sources)
        bot_html += "</small>"
    bot_html += "</div></div>"
    st.markdown(bot_html, unsafe_allow_html=True)
    
    if show_chunks and source_docs:
        with st.expander("🔍 Retrieved Chunks"):
            for i, chunk in enumerate(source_docs, 1):
                st.markdown(f"**Chunk {i}** *(from {os.path.basename(chunk.metadata.get('source', 'unknown'))})*")
                st.text(chunk.page_content[:400] + ("..." if len(chunk.page_content) > 400 else ""))
                st.divider()

st.divider()
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("💬 Messages", len(st.session_state.messages))
with col2:
    db_exists = os.path.exists("./vector_store")
    st.metric("📚 Index", "Ready ✅" if db_exists else "Missing ❌")
with col3:
    doc_count = len([f for f in os.listdir("./docs") if f.endswith((".txt", ".pdf"))]) if os.path.exists("./docs") else 0
    st.metric("📄 Documents", doc_count)
