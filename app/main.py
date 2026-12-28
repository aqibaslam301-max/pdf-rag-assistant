"""PDF RAG Assistant — ask questions about your documents.

Upload a PDF or text file, then ask questions in plain language. The
app chunks the document, indexes the chunks with TF-IDF, retrieves the
most relevant passages for each question, and answers with page
citations. Documents live in memory only (restarting the server
clears them), which keeps the demo simple and private.
"""

import io
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypdf import PdfReader

from .chunking import Chunk, chunk_pages
from .llm import llm_answer
from .retrieval import TfidfIndex, extractive_answer

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="PDF RAG Assistant")


@dataclass
class Document:
    id: str
    name: str
    pages: int
    chunks: list[Chunk] = field(default_factory=list)
    index: TfidfIndex | None = None


DOCUMENTS: dict[str, Document] = {}


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    document_id: str | None = None
    top_k: int = Field(default=4, ge=1, le=10)


def extract_pages(filename: str, data: bytes) -> list[str]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
        except Exception as exc:  # pypdf raises several error types
            raise HTTPException(422, "Could not read that PDF file.") from exc
        return [(page.extract_text() or "") for page in reader.pages]
    if suffix in {".txt", ".md"}:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(422, "Text file must be UTF-8 encoded.") from exc
        # Treat form feeds as page breaks; otherwise one page.
        return text.split("\f")
    raise HTTPException(415, "Only .pdf, .txt and .md files are supported.")


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "documents": len(DOCUMENTS),
        "llm_enabled": bool(os.environ.get("OPENAI_API_KEY")),
    }


@app.post("/api/documents")
async def upload_document(file: UploadFile = File(...)) -> dict:
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 10 MB.")
    if not data:
        raise HTTPException(422, "The uploaded file is empty.")
    pages = extract_pages(file.filename or "document", data)
    chunks = chunk_pages(pages)
    if not chunks:
        raise HTTPException(
            422, "No readable text found — scanned-image PDFs are not supported."
        )
    document = Document(
        id=uuid.uuid4().hex[:12],
        name=file.filename or "document",
        pages=len(pages),
        chunks=chunks,
        index=TfidfIndex(chunks),
    )
    DOCUMENTS[document.id] = document
    return {
        "id": document.id,
        "name": document.name,
        "pages": document.pages,
        "chunks": len(chunks),
    }


@app.get("/api/documents")
def list_documents() -> list[dict]:
    return [
        {"id": d.id, "name": d.name, "pages": d.pages, "chunks": len(d.chunks)}
        for d in DOCUMENTS.values()
    ]


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str) -> dict:
    if DOCUMENTS.pop(document_id, None) is None:
        raise HTTPException(404, "Document not found.")
    return {"deleted": document_id}


@app.post("/api/ask")
def ask(request: AskRequest) -> dict:
    if request.document_id:
        document = DOCUMENTS.get(request.document_id)
        if document is None:
            raise HTTPException(404, "Document not found.")
        targets = [document]
    else:
        targets = list(DOCUMENTS.values())
    if not targets:
        raise HTTPException(400, "Upload a document first.")

    # Search every selected document and merge by score, so a question
    # can span the whole library, not just one file.
    merged = []
    for document in targets:
        assert document.index is not None
        for result in document.index.search(request.question, top_k=request.top_k):
            merged.append((result.score, document, result))
    merged.sort(key=lambda item: item[0], reverse=True)
    top = merged[: request.top_k]
    results = [result for _, _, result in top]

    generated = llm_answer(request.question, results)
    answer = generated or extractive_answer(request.question, results)
    return {
        "answer": answer,
        "answer_source": "llm" if generated else "extractive",
        "sources": [
            {
                "document": document.name,
                "page": result.chunk.page,
                "score": result.score,
                "snippet": result.chunk.text.strip()[:400],
            }
            for _, document, result in top
        ],
    }


@app.get("/")
def index_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
