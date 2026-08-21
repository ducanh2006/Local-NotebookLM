"""Unit tests for Agentic RAG pipeline components."""

from __future__ import annotations

import tempfile
from pathlib import Path
from local_notebooklm.agent import (
    AgenticRAGPipeline,
    Citation,
    QueryRoute,
)
from local_notebooklm.vector_store import DocumentChunk, VectorStore


class MockLLM:
    """Mock LLM for isolated pipeline testing."""

    def __init__(self) -> None:
        pass

    def generate(self, prompt: str, **kwargs) -> Any:
        from local_notebooklm.llm import LLMResponse

        if "classify" in prompt.lower() or "router" in prompt.lower():
            if "hello" in prompt.lower():
                return LLMResponse(
                    thought="User greeted, direct answer.",
                    content='{"route": "DIRECT_ANSWER", "reason": "greeting"}',
                )
            return LLMResponse(
                thought="Specific document question.",
                content='{"route": "SINGLE_STEP_RAG", "reason": "factual question"}',
            )

        if "decompose" in prompt.lower():
            return LLMResponse(
                thought="Decomposing question.",
                content='{"subqueries": ["topic overview", "practical applications"]}',
            )

        return LLMResponse(
            thought="Synthesizing grounded answer.",
            content="Based on the documents, the system provides high precision [Source: test.txt, Page 1].",
        )


def test_agentic_rag_routing_heuristics() -> None:
    """Test router heuristics without LLM invocation."""
    vs = VectorStore(storage_dir=Path(tempfile.mkdtemp()))
    pipeline = AgenticRAGPipeline(llm=MockLLM(), vector_store=vs)

    # Empty vector store defaults to DIRECT_ANSWER
    route, reason, _ = pipeline.route_query("Hello there", has_documents=False)
    assert route == QueryRoute.DIRECT_ANSWER

    # Greeting heuristics
    route, reason, _ = pipeline.route_query("Hello", has_documents=True)
    assert route == QueryRoute.DIRECT_ANSWER

    # Summarize heuristic
    route, reason, _ = pipeline.route_query("Please summarize the document", has_documents=True)
    assert route == QueryRoute.SUMMARIZATION


def test_document_grading_and_citations() -> None:
    """Test document chunk relevance grading and citation generation."""
    vs = VectorStore(storage_dir=Path(tempfile.mkdtemp()))
    pipeline = AgenticRAGPipeline(llm=MockLLM(), vector_store=vs)

    chunks = [
        DocumentChunk(
            chunk_id="c1",
            doc_id="d1",
            filename="paper.pdf",
            page_number=3,
            text="Agentic RAG uses reflection and planning.",
            score=0.85,
        ),
        DocumentChunk(
            chunk_id="c2",
            doc_id="d1",
            filename="paper.pdf",
            page_number=4,
            text="Irrelevant text below threshold.",
            score=0.1,
        ),
    ]

    graded, evals, _ = pipeline.grade_documents(
        query="What does Agentic RAG use?", chunks=chunks
    )
    assert len(graded) == 1
    assert graded[0].chunk_id == "c1"

    answer, citations, _ = pipeline.generate_grounded_answer(
        query="What does Agentic RAG use?", graded_chunks=graded
    )
    assert len(citations) == 1
    assert citations[0].filename == "paper.pdf"
    assert citations[0].page_number == 3
    assert "Based on the documents" in answer
