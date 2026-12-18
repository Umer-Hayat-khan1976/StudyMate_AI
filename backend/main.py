import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from schemas import AskRequest, DocumentCreate
from rag import (
    add_document, answer_question, delete_document, get_documents,
    get_index_stats, initialize_storage, MAX_FILE_BYTES
)

load_dotenv()

APP_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = APP_DIR.parent / "frontend"

app = FastAPI(
    title="StudyMate AI API",
    description="A document-grounded study assistant powered by Gemini and RAG.",
    version="1.0.0",
)

origins = [
    item.strip()
    for item in os.getenv("ALLOWED_ORIGINS", "*").split(",")
    if item.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins if origins else ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def startup_event():
    initialize_storage()

@app.get("/")
def root():
    return {
        "name": "StudyMate AI",
        "message": "Your personal AI study companion is ready.",
        "docs": "/docs",
        "health": "/health",
    }

@app.get("/health")
def health():
    stats = get_index_stats()
    return {
        "status": "ok",
        "api_key_set": bool(os.getenv("GEMINI_API_KEY")),
        "documents": stats["documents"],
        "chunks": stats["chunks"],
    }

@app.get("/documents")
def list_documents():
    return {"documents": get_documents(), "total": len(get_documents())}

@app.post("/documents", status_code=201)
def create_document(payload: DocumentCreate):
    try:
        result = add_document(title=payload.title, text=payload.text, source_type="text")
        return {"message": "Document added successfully.", **result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

@app.post("/upload", status_code=201)
async def upload_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    extension = Path(filename).suffix.lower()
    if extension not in {".pdf", ".txt"}:
        raise HTTPException(status_code=400, detail="Only PDF and TXT files are supported.")

    content = await file.read(MAX_FILE_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File is too large. Maximum size is 10 MB.")

    try:
        if extension == ".pdf":
            from pypdf import PdfReader
            import io
            reader = PdfReader(io.BytesIO(content))
            pages = []
            for page_number, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    pages.append((page_number, page_text))
            if not pages:
                raise ValueError("No readable text found in this PDF. Scanned PDFs need OCR.")
            result = add_document(
                title=filename,
                text="",
                source_type="pdf",
                pages=pages,
                original_bytes=content,
            )
        else:
            text = content.decode("utf-8-sig", errors="replace").strip()
            if not text:
                raise ValueError("The TXT file does not contain readable text.")
            result = add_document(title=filename, text=text, source_type="txt")
        return {"message": "Document uploaded and indexed successfully.", **result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not process document: {exc}")

@app.post("/ask")
def ask(payload: AskRequest):
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(status_code=503, detail="Gemini API key is not configured on the server.")
    try:
        result = answer_question(payload.question, payload.top_k)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

@app.delete("/documents/{title}")
def remove_document(title: str):
    try:
        delete_document(title)
        return {"message": f"'{title}' was deleted."}
    except KeyError:
        raise HTTPException(status_code=404, detail="Document not found.")

if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

@app.get("/app-home", include_in_schema=False)
def frontend_home():
    index = FRONTEND_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="Frontend file not found.")
    return FileResponse(index)
