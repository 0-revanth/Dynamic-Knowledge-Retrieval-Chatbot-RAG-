# 🧠 RAG Knowledge Chatbot

A local **Retrieval-Augmented Generation (RAG)** chatbot that answers questions from your own documents. Built with LangChain, FAISS, HuggingFace Embeddings, Ollama (LLaMA 3), and Streamlit.

---

## 📐 Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        USER QUERY                           │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│              RETRIEVAL (FAISS Vector Store)                  │
│  Query → Embedding → Similarity Search → Top-K Chunks       │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│              AUGMENTATION (Prompt Builder)                   │
│  Combine retrieved chunks + user question into a prompt      │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│              GENERATION (Ollama – LLaMA 3)                   │
│  LLM reads context and generates a grounded answer           │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
                     📤 ANSWER + SOURCES
```

---

## 📁 Data Indexing Method

Documents are indexed **once** using `ingest.py` before the chatbot runs.

```
docs/ folder (.txt / .pdf)
        │
        ▼
  DirectoryLoader         ← Loads all .txt and .pdf files
        │
        ▼
  RecursiveCharacterTextSplitter
    chunk_size    = 500 chars
    chunk_overlap = 50 chars   ← Preserves context between chunks
        │
        ▼
  HuggingFace Embeddings  ← all-MiniLM-L6-v2 (runs locally, free)
        │
        ▼
  FAISS Vector Store      ← Saved to ./vector_store/
```

At query time, the user's question is embedded using the same model and the **Top-4 most similar chunks** are retrieved via cosine similarity.

---

## 🗂️ Project Structure

```
RAG/
├── docs/               # Place your .txt or .pdf documents here
├── vector_store/       # Auto-generated FAISS index (after ingest)
├── app.py              # Streamlit chatbot UI
├── rag_chain.py        # Core RAG logic (retrieval + LLM chain)
├── ingest.py           # One-time document indexing script
├── requirements.txt    # Python dependencies
└── install.bat         # Windows dependency installer
```

---

## ⚙️ Tech Stack

| Component        | Tool / Library                       |
|------------------|--------------------------------------|
| UI               | Streamlit                            |
| LLM              | Ollama (LLaMA 3) — runs locally      |
| Embeddings       | HuggingFace `all-MiniLM-L6-v2`       |
| Vector Store     | FAISS (Facebook AI Similarity Search)|
| RAG Framework    | LangChain (LCEL pipeline)            |
| Document Loaders | LangChain Community loaders          |

---

## 🚀 How to Run

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) installed and running

### Step 1 — Install Ollama & Pull Model
```bash
ollama pull llama3
```

### Step 2 — Install Python Dependencies

**Windows (recommended):**
```bash
install.bat
```

**Or manually:**
```bash
pip install -r requirements.txt
pip install streamlit
```

### Step 3 — Add Your Documents
Drop `.txt` or `.pdf` files into the `docs/` folder.

### Step 4 — Index Documents
```bash
python ingest.py
```
Output:
```
[1/4] Loading documents from './docs'...
    ✓ Loaded 3 document(s).
[2/4] Splitting documents into chunks...
    ✓ Created 87 chunks.
[3/4] Generating embeddings (this may take a moment)...
[4/4] Building FAISS index and saving to disk...
    ✓ Vector store saved to './vector_store'.

✅ Ingestion complete! You can now run 'streamlit run app.py'.
```

### Step 5 — Launch the App
```bash
streamlit run app.py
```
Open **http://localhost:8501** in your browser.

---

## 💬 Example Outputs

**Query within documents:**
```
User:  What is the fee for B.Tech?
Bot:   The annual fee for B.Tech programs is ₹85,000 per year,
       excluding hostel and mess charges.
       📚 Sources: college_faq.txt
```

**Out-of-scope query:**
```
User:  Where is the Taj Mahal?
Bot:   I'm sorry, I don't have information about that in my
       knowledge base.
       📚 Sources: Revanth_resume-2.pdf  college_faq.txt
```

---

## 🔧 Configuration

Open `rag_chain.py` to adjust:

```python
OLLAMA_MODEL = "llama3"            # Change to any Ollama model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 4                          # Number of chunks retrieved per query
```

Open `ingest.py` to adjust chunk settings:
```python
chunk_size    = 500   # Characters per chunk
chunk_overlap = 50    # Overlap between chunks
```

---

## 📝 Notes

- Run `python ingest.py` again whenever you add new documents.
- You can also upload documents from the sidebar in the app — click **🔄 Re-index Documents** after uploading.
- The chatbot only answers from your provided documents and will not make up answers outside its knowledge base.
