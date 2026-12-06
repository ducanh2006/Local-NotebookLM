"""FastAPI backend server for Local Agentic Document RAG."""

from __future__ import annotations

import json
import logging
import shutil
import uuid
from pathlib import Path
from typing import Any, Iterator, Optional
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from local_notebooklm.agent import (
    AgenticRAGPipeline,
    AgenticRAGResponse,
    Citation,
    QueryRoute,
    ReasoningStep,
)
from local_notebooklm.chunking import RecursiveChunker
from local_notebooklm.config import config
from local_notebooklm.document_loader import DocumentLoader
from local_notebooklm.vector_store import get_vector_store

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("local_notebooklm.server")

# Initialize FastAPI application
app = FastAPI(
    title="Local Agentic RAG API",
    description="Offline Agentic Document RAG powered by a local GGUF LLM & optional CUDA acceleration",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pipelines and components
vector_store = get_vector_store()
chunker = RecursiveChunker()
rag_pipeline = AgenticRAGPipeline(vector_store=vector_store)


# Pydantic Request/Response Models
class DocumentUploadResponse(BaseModel):
    """Response returned upon successful document upload and indexing."""

    doc_id: str
    filename: str
    file_type: str
    total_pages: int
    total_chunks: int
    message: str


class DocumentInfo(BaseModel):
    """Metadata for an indexed document."""

    doc_id: str
    filename: str
    total_chunks: int
    page_count: int


class DocumentListResponse(BaseModel):
    """List of all currently indexed documents."""

    documents: list[DocumentInfo]
    total_documents: int


class QueryRequest(BaseModel):
    """Payload for submitting a query to the Agentic RAG engine."""

    query: str = Field(min_length=1, description="User query or question.")
    chat_history: Optional[list[dict[str, str]]] = Field(
        default=None, description="Previous conversation turns."
    )
    doc_id_filter: Optional[str] = Field(
        default=None, description="Optional document ID to restrict search."
    )


class HealthResponse(BaseModel):
    """System health and hardware status."""

    status: str
    model: str
    gpu_layers: int
    context_window: int
    indexed_documents: int
    total_chunks: int


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Check API health and status of local model and vector store."""
    docs = vector_store.list_documents()
    return HealthResponse(
        status="healthy",
        model=config.model_path.name,
        gpu_layers=config.n_gpu_layers,
        context_window=config.n_ctx,
        indexed_documents=len(docs),
        total_chunks=len(vector_store.chunks),
    )


@app.get("/")
async def root_info() -> dict[str, Any]:
    """Root endpoint detailing available API operations."""
    return {
        "name": "Local Agentic RAG API",
        "version": "0.2.0",
        "description": "Fully offline Agentic RAG with a local GGUF LLM & optional GPU acceleration",
        "endpoints": [
            {"path": "/health", "method": "GET", "desc": "Health & GPU status"},
            {"path": "/api/documents/upload", "method": "POST", "desc": "Upload & Index file"},
            {"path": "/api/documents", "method": "GET", "desc": "List indexed files"},
            {"path": "/api/documents/{doc_id}", "method": "DELETE", "desc": "Delete document"},
            {"path": "/api/query", "method": "POST", "desc": "Execute Agentic RAG query"},
            {"path": "/api/chat", "method": "POST", "desc": "Multi-turn chat"},
            {"path": "/api/chat/stream", "method": "POST", "desc": "SSE streaming chat"},
            {"path": "/api/vector_store/clear", "method": "POST", "desc": "Clear all indices"},
        ],
    }


@app.post("/api/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)) -> DocumentUploadResponse:
    """Upload and index a document (PDF, TXT, MD, DOCX)."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )

    doc_id = str(uuid.uuid4())[:8]
    config.docs_dir.mkdir(parents=True, exist_ok=True)
    saved_path = config.docs_dir / f"{doc_id}_{file.filename}"

    # Save uploaded file
    try:
        with open(saved_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as exc:
        logger.error("Failed to save uploaded file: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save file: {exc}",
        ) from exc

    # Parse and chunk document
    try:
        parsed_doc = DocumentLoader.load_document(saved_path, doc_id=doc_id)
        chunks = chunker.chunk_document(parsed_doc)

        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Document contained no extractable text content.",
            )

        # Index in vector store
        vector_store.add_chunks(chunks)

        logger.info(
            "Indexed document %s (%s) with %d chunks.",
            file.filename,
            doc_id,
            len(chunks),
        )

        return DocumentUploadResponse(
            doc_id=doc_id,
            filename=file.filename,
            file_type=parsed_doc.file_type,
            total_pages=parsed_doc.total_pages,
            total_chunks=len(chunks),
            message="Document successfully uploaded, chunked, and indexed.",
        )
    except Exception as exc:
        logger.error("Error processing document %s: %s", file.filename, exc)
        # Clean up file on failure
        if saved_path.exists():
            saved_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document processing failed: {exc}",
        ) from exc


@app.get("/api/documents", response_model=DocumentListResponse)
async def list_documents() -> DocumentListResponse:
    """List all indexed documents in the local vector store."""
    docs = vector_store.list_documents()
    items = [DocumentInfo(**doc) for doc in docs]
    return DocumentListResponse(documents=items, total_documents=len(items))


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str) -> dict[str, Any]:
    """Delete a document and all its indexed chunks."""
    deleted_count = vector_store.delete_document(doc_id)
    if deleted_count == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{doc_id}' not found in index.",
        )

    # Clean up corresponding file on disk
    for f in config.docs_dir.glob(f"{doc_id}_*"):
        try:
            f.unlink()
        except Exception as exc:
            logger.warning("Could not delete file %s: %s", f, exc)

    return {
        "status": "success",
        "doc_id": doc_id,
        "deleted_chunks": deleted_count,
        "message": f"Document {doc_id} and its {deleted_count} chunks were removed.",
    }


@app.post("/api/vector_store/clear")
async def clear_all_documents() -> dict[str, str]:
    """Clear all documents from the vector store and delete storage files."""
    vector_store.clear()
    for f in config.docs_dir.glob("*"):
        if f.is_file():
            try:
                f.unlink()
            except Exception:
                pass
    return {"status": "success", "message": "Vector store and document library cleared."}


@app.post("/api/query", response_model=AgenticRAGResponse)
async def run_query(request: QueryRequest) -> AgenticRAGResponse:
    """Execute full Agentic RAG reasoning and retrieval pipeline for a query."""
    try:
        response = rag_pipeline.run(
            query=request.query,
            chat_history=request.chat_history,
            doc_id_filter=request.doc_id_filter,
        )
        return response
    except Exception as exc:
        logger.error("Error executing Agentic RAG query: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Agentic RAG pipeline execution failed: {exc}",
        ) from exc


@app.post("/api/chat", response_model=AgenticRAGResponse)
async def chat_endpoint(request: QueryRequest) -> AgenticRAGResponse:
    """Chat endpoint supporting multi-turn conversation with Agentic RAG."""
    return await run_query(request)


def _jsonable(obj: Any) -> Any:
    """Convert Pydantic models / nested structures into JSON-serializable data."""
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


@app.post("/api/chat/stream")
async def chat_stream(request: QueryRequest) -> StreamingResponse:
    """SSE streaming chat endpoint.

    Emits ordered Server-Sent Events: ``stage`` -> ``token`` -> ``citation`` -> ``done``.
    Each SSE message is ``event: <type>`` + ``data: <json>``; format ``data: {json}\\n\\n``.
    Existing ``/api/query`` and ``/api/chat`` remain unchanged for backward compatibility.
    """

    def event_stream() -> Iterator[str]:
        try:
            for event in rag_pipeline.stream_run(
                query=request.query,
                chat_history=request.chat_history,
                doc_id_filter=request.doc_id_filter,
            ):
                event_type = str(event.get("type", "message"))
                payload = _jsonable(event)
                yield f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except Exception as exc:  # noqa: BLE001
            logger.error("SSE streaming error: %s", exc)
            yield f"event: error\ndata: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)