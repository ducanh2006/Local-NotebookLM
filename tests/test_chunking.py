"""Unit tests for RecursiveChunker."""

from __future__ import annotations

import tempfile
from pathlib import Path
from local_notebooklm.chunking import RecursiveChunker
from local_notebooklm.document_loader import DocumentLoader


def test_recursive_chunker() -> None:
    """Test recursive chunker splits long paragraphs into chunks with metadata."""
    sample_text = (
        "Artificial Intelligence is transforming modern document processing. "
        "Agentic RAG pipelines incorporate planning, reflection, and self-correction. "
        "These architectures evaluate candidate chunks before synthesizing answers. "
        "By doing so, hallucinations are minimized and source citations are grounded."
    )

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(sample_text)
        temp_path = Path(f.name)

    try:
        doc = DocumentLoader.load_document(temp_path)
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)
        chunks = chunker.chunk_document(doc)

        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk.doc_id == doc.doc_id
            assert chunk.filename == doc.filename
            assert chunk.page_number == 1
            assert len(chunk.text) > 0
            assert chunk.chunk_id.startswith(doc.doc_id)
    finally:
        if temp_path.exists():
            temp_path.unlink()
