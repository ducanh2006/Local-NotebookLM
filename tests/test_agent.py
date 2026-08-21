"""Unit tests for LangGraph Agentic RAG pipeline components."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any
from local_notebooklm.agent import (
    AgenticRAGPipeline,
    Citation,
    QueryRoute,
)
from local_notebooklm.llm import LLMResponse
from local_notebooklm.vector_store import DocumentChunk, VectorStore


class MockLLM:
    """Mock LLM for isolated pipeline testing."""

    def __init__(self) -> None:
        pass

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        prompt_lower = prompt.lower()
        sys_lower = (system_prompt or "").lower()

        if "assess whether the user's message requires retrieving" in prompt_lower:
            # Check message line
            for line in prompt_lower.splitlines():
                if line.startswith('message: "'):
                    msg_content = line[10:].rstrip('"')
                    if any(g in msg_content for g in ["hello", "hi", "how are you"]):
                        return LLMResponse(thought="Greeting detected", content="DIRECT")
            return LLMResponse(thought="Knowledge query", content="RETRIEVE")

        if "grader assessing relevance" in prompt_lower:
            if "irrelevant" in prompt_lower:
                return LLMResponse(
                    thought="Not relevant context", content='{"binary_score": "no"}'
                )
            return LLMResponse(
                thought="Relevant context", content='{"binary_score": "yes"}'
            )

        if "reason about the underlying semantic intent" in prompt_lower:
            return LLMResponse(
                thought="Rewriting search query", content="agentic rag overview"
            )

        if "helpful and friendly ai assistant" in sys_lower:
            return LLMResponse(
                thought="Direct friendly answer",
                content="Hello! How can I help you today?",
            )

        return LLMResponse(
            thought="Synthesizing grounded answer",
            content="Agentic RAG combines retrieval with decision making [Source: paper.pdf, Page 3].",
        )


def test_agentic_rag_direct_greeting() -> None:
    """Test agent deciding direct conversational response for greetings."""
    vs = VectorStore(storage_dir=Path(tempfile.mkdtemp()))
    pipeline = AgenticRAGPipeline(llm=MockLLM(), vector_store=vs)

    response = pipeline.run("Hello there! How are you?")
    assert response.route == QueryRoute.DIRECT_ANSWER
    assert "Hello" in response.answer
    assert len(response.citations) == 0
    assert len(response.reasoning_steps) >= 1
    assert response.reasoning_steps[0].details.get("action") == "direct_response"


def test_agentic_rag_document_retrieval_and_citations() -> None:
    """Test agent retrieving document excerpts and synthesizing answer."""
    vs = VectorStore(storage_dir=Path(tempfile.mkdtemp()))
    vs.add_chunks(
        [
            DocumentChunk(
                chunk_id="c1",
                doc_id="d1",
                filename="paper.pdf",
                page_number=3,
                text="Agentic RAG uses reflection and planning.",
                score=0.85,
            )
        ]
    )
    pipeline = AgenticRAGPipeline(llm=MockLLM(), vector_store=vs)

    response = pipeline.run("What does Agentic RAG use?")
    assert response.route == QueryRoute.RETRIEVAL_RAG
    assert len(response.citations) >= 1
    assert response.citations[0].filename == "paper.pdf"
    assert response.citations[0].page_number == 3
    assert len(response.reasoning_steps) >= 3
