"""Integration tests for FastAPI server endpoints."""

from __future__ import annotations

import io
from fastapi.testclient import TestClient
from local_notebooklm.config import config
from local_notebooklm.server import app

client = TestClient(app)


def test_health_endpoint() -> None:
    """Test health check returns system parameters and healthy status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model"] == config.model_path.name


def test_root_endpoint() -> None:
    """Test root API documentation endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "Local Agentic RAG API" in data["name"]
    assert len(data["endpoints"]) >= 4


def test_document_upload_and_list() -> None:
    """Test uploading a text document and listing it in documents endpoint."""
    file_content = b"Local Agentic RAG enables autonomous document retrieval and reflection."
    files = {"file": ("test_doc.txt", io.BytesIO(file_content), "text/plain")}

    upload_resp = client.post("/api/documents/upload", files=files)
    assert upload_resp.status_code == 200
    upload_data = upload_resp.json()
    assert upload_data["filename"] == "test_doc.txt"
    assert upload_data["total_chunks"] >= 1
    doc_id = upload_data["doc_id"]

    # List documents
    list_resp = client.get("/api/documents")
    assert list_resp.status_code == 200
    list_data = list_resp.json()
    assert any(d["doc_id"] == doc_id for d in list_data["documents"])

    # Delete document
    del_resp = client.delete(f"/api/documents/{doc_id}")
    assert del_resp.status_code == 200
    del_data = del_resp.json()
    assert del_data["status"] == "success"
