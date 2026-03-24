# Core RAG logic and LLM integration
import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import OllamaLLM

# Model configuration
VECTOR_DB_PATH = "./vector_store"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3"

TOP_K = 4
# Define the prompt template for the LLM
PROMPT_TEMPLATE = """You are a helpful assistant. Use ONLY the context below to answer
the user's question. If the answer is not in the context, say:
"I'm sorry, I don't have information about that in my knowledge base."

Context:
{context}

Question: {question}

Answer:"""

PROMPT = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)


# Initialize the Ollama language model
def load_llm():
    return OllamaLLM(model=OLLAMA_MODEL)


# Construct the retrieval-augmented generation pipeline
def build_rag_chain():
    if not os.path.exists(VECTOR_DB_PATH):
        raise FileNotFoundError(
            f"Vector store not found at '{VECTOR_DB_PATH}'. "
            "Please run 'python ingest.py' first."
        )
    
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = FAISS.load_local(
        VECTOR_DB_PATH, embeddings, allow_dangerous_deserialization=True
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
    
    llm = load_llm()

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )

    return chain, retriever


# Execute the RAG chain with a user query
def ask(chain_tuple, question: str) -> dict:
    chain, retriever = chain_tuple
    source_docs = retriever.invoke(question)
    answer = chain.invoke(question).strip()
    sources = list({
        os.path.basename(doc.metadata.get("source", "unknown"))
        for doc in source_docs
    })

    return {
        "answer": answer,
        "sources": sources,
        "source_docs": source_docs
    }



