"""End-to-end integration test for Agentic RAG on real PDF documents."""

from __future__ import annotations

import tempfile
from pathlib import Path
import pytest

from local_notebooklm.agent import AgenticRAGPipeline, QueryRoute
from local_notebooklm.chunking import RecursiveChunker
from local_notebooklm.config import config
from local_notebooklm.document_loader import DocumentLoader
from local_notebooklm.llm import LocalLLM
from local_notebooklm.vector_store import VectorStore


@pytest.mark.skipif(
    not config.model_path.exists(),
    reason=f"Model {config.model_path} not found.",
)
def test_end_to_end_agentic_rag_pdf() -> None:
    """Test full ingestion, indexing, and multi-step querying on a real PDF document."""
    sample_pdf = Path("examples/MoshiVis.pdf")
    if not sample_pdf.exists():
        pytest.skip("examples/MoshiVis.pdf not found.")

    with tempfile.TemporaryDirectory() as temp_dir:
        storage_path = Path(temp_dir)
        vs = VectorStore(storage_dir=storage_path)

        # 1. Ingestion & Chunking
        doc = DocumentLoader.load_document(sample_pdf, doc_id="moshivis_test")
        assert len(doc.pages) > 0

        chunker = RecursiveChunker(chunk_size=500, chunk_overlap=100)
        chunks = chunker.chunk_document(doc)
        assert len(chunks) > 0

        vs.add_chunks(chunks)
        assert len(vs.chunks) == len(chunks)

        # 2. Pipeline Execution
        llm = LocalLLM.get_instance()
        pipeline = AgenticRAGPipeline(llm=llm, vector_store=vs)

        # Query: Factual question about the document
        response = pipeline.run(
            query="What is MoshiVis and what is its main objective or method?",
        )

        assert response is not None
        assert response.route in [
            QueryRoute.SINGLE_STEP_RAG,
            QueryRoute.MULTI_STEP_RAG,
            QueryRoute.SUMMARIZATION,
        ]
        assert len(response.answer.strip()) > 0
        assert len(response.reasoning_steps) >= 3
        # Should contain citations
        assert len(response.citations) > 0
        assert any("MoshiVis.pdf" in c.filename for c in response.citations)
