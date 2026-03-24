import os
from langchain_community.document_loaders import TextLoader, PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS



# Configuration for ingestion paths and models
DOCS_DIR = "./docs"         
VECTOR_DB_PATH = "./vector_store"  

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Load all text and PDF files from the given directory
def load_documents(docs_dir: str):
    print(f"[1/4] Loading documents from '{docs_dir}'...")
    
    documents = []
    
    txt_loader = DirectoryLoader(docs_dir, glob="**/*.txt", loader_cls=TextLoader,
                                 loader_kwargs={"encoding": "utf-8"})
    documents.extend(txt_loader.load())
    
    pdf_loader = DirectoryLoader(docs_dir, glob="**/*.pdf", loader_cls=PyPDFLoader)
    documents.extend(pdf_loader.load())
    
    print(f"    ✓ Loaded {len(documents)} document(s).")
    return documents


# Split documents into smaller text chunks for vectorization
def split_documents(documents):
    print("[2/4] Splitting documents into chunks...")
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    chunks = splitter.split_documents(documents)
    print(f"    ✓ Created {len(chunks)} chunks.")
    return chunks


# Generate document embeddings and build the FAISS vector database
def build_vector_store(chunks):
    print("[3/4] Generating embeddings (this may take a moment)...")
    
    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    
    print("[4/4] Building FAISS index and saving to disk...")
    vector_store = FAISS.from_documents(chunks, embedding_model)
    vector_store.save_local(VECTOR_DB_PATH)
    
    print(f"    ✓ Vector store saved to '{VECTOR_DB_PATH}'.")
    return vector_store


# Run ingestion pipeline
if __name__ == "__main__":
    docs = load_documents(DOCS_DIR)
    
    if not docs:
        print("⚠  No documents found. Add .txt or .pdf files to the 'docs/' folder.")
    else:
        chunks = split_documents(docs)
        build_vector_store(chunks)
        print("\n✅ Ingestion complete! You can now run 'streamlit run app.py'.")
