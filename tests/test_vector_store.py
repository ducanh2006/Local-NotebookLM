"""Unit tests for VectorStore and hybrid search."""

from __future__ import annotations

import tempfile
from pathlib import Path
from local_notebooklm.config import config
from local_notebooklm.vector_store import DocumentChunk, VectorStore, get_vector_store


def test_vector_store_operations() -> None:
    """Test adding, searching, and deleting chunks in VectorStore."""
    with tempfile.TemporaryDirectory() as temp_dir:
        storage_path = Path(temp_dir)
        vs = VectorStore(storage_dir=storage_path)

        chunks = [
            DocumentChunk(
                chunk_id="doc1_c1",
                doc_id="doc1",
                filename="ai_overview.txt",
                page_number=1,
                text="Transformer architecture powers modern LLMs and agentic reasoning systems.",
            ),
            DocumentChunk(
                chunk_id="doc1_c2",
                doc_id="doc1",
                filename="ai_overview.txt",
                page_number=2,
                text="Vector databases store dense embeddings for semantic nearest neighbor search.",
            ),
            DocumentChunk(
                chunk_id="doc2_c1",
                doc_id="doc2",
                filename="cooking_recipes.txt",
                page_number=1,
                text="To make delicious sourdough bread, mix flour, water, salt, and starter.",
            ),
        ]

        # Add chunks
        vs.add_chunks(chunks)
        assert len(vs.chunks) == 3

        # List documents
        doc_list = vs.list_documents()
        assert len(doc_list) == 2

        # Search query matching doc1
        results = vs.search(query="transformer architecture in llm", top_k=2)
        assert len(results) > 0
        assert results[0].chunk.doc_id == "doc1"
        assert "Transformer" in results[0].chunk.text

        # Delete doc1
        deleted = vs.delete_document("doc1")
        assert deleted == 2
        assert len(vs.chunks) == 1

        # Confirm reload from disk
        vs_reloaded = VectorStore(storage_dir=storage_path)
        assert len(vs_reloaded.chunks) == 1
        assert vs_reloaded.chunks[0].doc_id == "doc2"


def test_get_vector_store_local_backend(monkeypatch, tmp_path) -> None:
    """Factory returns the local VectorStore when vector_backend='local'."""
    monkeypatch.setattr(config, "vector_backend", "local")
    preset = VectorStore(storage_dir=tmp_path)
    monkeypatch.setattr(VectorStore, "_instance", preset)

    store = get_vector_store()
    assert store is preset


def test_get_vector_store_qdrant_fallback(monkeypatch, tmp_path) -> None:
    """Factory falls back to local VectorStore if Qdrant is unavailable."""
    monkeypatch.setattr(config, "vector_backend", "qdrant")

    import local_notebooklm.qdrant_store as qs

    def _boom(*args, **kwargs):
        raise RuntimeError("qdrant unavailable")

    monkeypatch.setattr(qs.QdrantVectorStore, "get_instance", classmethod(_boom))
    local = VectorStore(storage_dir=tmp_path)
    monkeypatch.setattr(VectorStore, "_instance", local)

    store = get_vector_store()
    assert store is local
