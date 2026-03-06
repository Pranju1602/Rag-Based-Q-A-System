import os
import chromadb
from groq import Groq
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# ── Embedding model (runs locally, no API key needed) ──────────────────────
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
embedder = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

# ── ChromaDB (in-memory, resets on restart) ────────────────────────────────
chroma_client = chromadb.Client()

# ── Groq client ────────────────────────────────────────────────────────────
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


# ──────────────────────────────────────────────────────────────────────────
# 1. INGEST  — extract text → chunk → embed → store in ChromaDB
# ──────────────────────────────────────────────────────────────────────────
def ingest_pdf(pdf_bytes, collection_name):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    full_text = "\n".join(
        page.get_text() for page in doc
    )

    if not full_text.strip():
        raise ValueError("Could not extract any text from the PDF.")

    # --- Chunk text ---
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_text(full_text)

    # --- Embed chunks ---
    embeddings = embedder.embed_documents(chunks)

    # --- Store in ChromaDB (recreate collection so re-uploads work) ---
    try:
        chroma_client.delete_collection(collection_name)
    except Exception:
        pass

    collection = chroma_client.create_collection(collection_name)
    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
    )

    return len(chunks)


# ──────────────────────────────────────────────────────────────────────────
# 2. RETRIEVE  — embed question → similarity search in ChromaDB
# ──────────────────────────────────────────────────────────────────────────
def retrieve_context(question: str, collection_name: str, top_k: int = 6) -> str:
    """
    Embed the question and return the top-k most relevant chunks as a
    single context string.
    """
    collection = chroma_client.get_collection(collection_name)
    query_embedding = embedder.embed_query(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    chunks = results["documents"][0]  # list of strings
    return "\n\n".join(chunks)


# ──────────────────────────────────────────────────────────────────────────
# 3. GENERATE  — build prompt → call Groq LLaMA 3 → return answer
# ──────────────────────────────────────────────────────────────────────────
def generate_answer(question: str, context: str) -> str:
    """
    Send context + question to Groq (LLaMA 3) and return the answer.
    """
   
    system_prompt = (
    "You are a helpful assistant. Answer the user's question based on "
    "the provided context. Be as helpful as possible. "
    "If the context has partial information, use it to give the best answer. "
    "Only if there is absolutely no relevant information, say "
    "'I could not find this information in the document.'"
)

    user_prompt = f"""Context:
{context}

Question: {question}

Answer:"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=512,
    )

    return response.choices[0].message.content.strip()


# ──────────────────────────────────────────────────────────────────────────
# 4. FULL PIPELINE  — retrieve + generate in one call
# ──────────────────────────────────────────────────────────────────────────
def rag_query(question: str, collection_name: str) -> dict:
    """
    Full RAG pipeline: retrieve relevant chunks, then generate answer.
    Returns a dict with 'answer' and 'context_used'.
    """
    context = retrieve_context(question, collection_name)
    answer  = generate_answer(question, context)
    return {"answer": answer, "context_used": context}