import uuid
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_pipeline import ingest_pdf, rag_query

app = FastAPI(
    title="RAG PDF Q&A System",
    description="Upload a PDF and ask questions — powered by Groq LLaMA 3 + ChromaDB",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory session store (collection_name per session) ─────────────────
sessions: dict[str, str] = {}


# ──────────────────────────────────────────────────────────────────────────
# REQUEST / RESPONSE MODELS
# ──────────────────────────────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    session_id: str
    question: str

class UploadResponse(BaseModel):
    session_id: str
    chunks_stored: int
    message: str

class AnswerResponse(BaseModel):
    session_id: str
    question: str
    answer: str
    context_used: str


# ──────────────────────────────────────────────────────────────────────────
# ROUTES
# ──────────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "RAG PDF Q&A System is running! Visit /docs for API docs."}


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF file.
    Returns a session_id — use it for all future /ask calls.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await file.read()

    # Create a unique collection name for this session
    session_id      = str(uuid.uuid4())
    collection_name = f"pdf_{session_id.replace('-', '_')}"

    try:
        chunks = ingest_pdf(pdf_bytes, collection_name)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    sessions[session_id] = collection_name

    return UploadResponse(
        session_id=session_id,
        chunks_stored=chunks,
        message=f"PDF uploaded and indexed successfully! {chunks} chunks stored.",
    )


@app.post("/ask", response_model=AnswerResponse)
def ask_question(body: QuestionRequest):
    """
    Ask a question about the uploaded PDF.
    Requires the session_id returned from /upload.
    """
    collection_name = sessions.get(body.session_id)
    if not collection_name:
        raise HTTPException(
            status_code=404,
            detail="Session not found. Please upload a PDF first.",
        )

    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    result = rag_query(body.question, collection_name)

    return AnswerResponse(
        session_id=body.session_id,
        question=body.question,
        answer=result["answer"],
        context_used=result["context_used"],
    )


@app.delete("/session/{session_id}")
def delete_session(session_id: str):
    """
    Delete a session and free up memory.
    """
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found.")
    del sessions[session_id]
    return {"message": "Session deleted successfully."}