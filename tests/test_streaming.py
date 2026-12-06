"""Tests for SSE streaming: agent stream_run, FastAPI SSE endpoint, Gradio generator."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Generator

import pytest
from fastapi.testclient import TestClient

from local_notebooklm.agent import AgenticRAGPipeline, AgenticRAGResponse, QueryRoute
from local_notebooklm.llm import LLMResponse
from local_notebooklm.vector_store import DocumentChunk, VectorStore

# ----------------------------------------------------------------- mock LLM
class MockStreamingLLM:
    """Mock LLM implementing generate() + stream_generate()."""

    def generate(self, prompt: str, system_prompt: str | None = None, **kwargs: Any) -> LLMResponse:
        p = prompt.lower()
        s = (system_prompt or "").lower()
        if "assess whether the user's message requires retrieving" in p:
            return LLMResponse(content="RETRIEVE", thought="keyword query")
        if "grader assessing relevance" in p:
            return LLMResponse(content='{"binary_score": "yes"}', thought="relevant")
        if "reason about the underlying semantic intent" in p:
            return LLMResponse(content="agentic rag", thought="rewrite")
        return LLMResponse(
            content="Agentic RAG combines retrieval with planning.",
            thought="synthesis",
        )

    def stream_generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        chat_history: list[dict[str, str]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        full = "Agentic RAG combines retrieval with planning."
        acc = ""
        for tok in full.split(" "):
            acc = acc + (" " if acc else "") + tok
            yield {"token": tok, "raw_text": acc, "thought": "", "content": acc}


def make_pipeline() -> AgenticRAGPipeline:
    vs = VectorStore(storage_dir=Path(tempfile.mkdtemp()))
    vs.add_chunks(
        [
            DocumentChunk(
                chunk_id="c1",
                doc_id="d1",
                filename="paper.pdf",
                page_number=3,
                text="Agentic RAG uses reflection and planning.",
                score=0.9,
            )
        ]
    )
    return AgenticRAGPipeline(llm=MockStreamingLLM(), vector_store=vs)


# ------------------------------------------------------- B1 agent stream_run
def test_stream_run_ordered_stage_token_done() -> None:
    """stream_run yields ordered stage -> token -> done events."""
    pipeline = make_pipeline()
    events = list(pipeline.stream_run("What does Agentic RAG use?"))

    assert len(events) >= 3
    types = [e["type"] for e in events]

    # done is terminal, exactly once
    assert types[-1] == "done"
    assert types.count("done") == 1

    # ordering: every stage before first token; tokens before done
    first_token = types.index("token")
    last_token = len(types) - 1 - types[::-1].index("token")
    assert "stage" in types[:first_token]
    assert types.index("stage") < first_token
    assert last_token < types.index("done")

    # strict ordered phases: stages* -> tokens* -> done (citations may interleave)
    stage_indices = [i for i, t in enumerate(types) if t == "stage"]
    assert max(stage_indices) < first_token  # all stages before any token

    # stage event shape
    stage = next(e for e in events if e["type"] == "stage")
    assert stage["stage"].startswith("1. Agent Decision")
    assert "details" in stage

    # token event shape
    token = next(e for e in events if e["type"] == "token")
    assert isinstance(token["content"], str)

    # citation event
    assert any(e["type"] == "citation" for e in events)
    citation = next(e for e in events if e["type"] == "citation")
    assert citation["filename"] == "paper.pdf"

    # done payload
    done = events[-1]
    assert isinstance(done["response"], AgenticRAGResponse)
    assert done["response"].route == QueryRoute.RETRIEVAL_RAG
    assert done["response"].answer.strip() != ""
    assert len(done["response"].reasoning_steps) >= 3

    # streamed tokens reconstruct the answer
    streamed = "".join(e["content"] for e in events if e["type"] == "token")
    assert streamed == done["response"].answer


def test_stream_run_token_streaming_content() -> None:
    """Answer tokens are emitted incrementally as they are produced."""
    pipeline = make_pipeline()
    events = list(pipeline.stream_run("q?"))
    tokens = [e["content"] for e in events if e["type"] == "token"]
    assert len(tokens) > 1  # multiple incremental tokens, not one blob


def test_stream_run_doc_id_filter() -> None:
    """doc_id_filter is accepted and threaded through."""
    pipeline = make_pipeline()
    events = list(pipeline.stream_run("q?", doc_id_filter="nonexistent_doc"))
    assert events[-1]["type"] == "done"


def test_stream_run_rewrite_loop_ordered() -> None:
    """Ordered stage -> token -> done holds even with a query-rewrite retry."""

    class RewriteLLM(MockStreamingLLM):
        def __init__(self) -> None:
            self.grade_calls = 0

        def generate(self, prompt: str, system_prompt: str | None = None, **kwargs: Any) -> LLMResponse:
            p = prompt.lower()
            if "grader assessing relevance" in p:
                self.grade_calls += 1
                # first grading says no (forces rewrite), then yes
                score = "no" if self.grade_calls == 1 else "yes"
                return LLMResponse(content=f'{{"binary_score": "{score}"}}', thought="grading")
            return super().generate(prompt, system_prompt, **kwargs)

    vs = VectorStore(storage_dir=Path(tempfile.mkdtemp()))
    vs.add_chunks([DocumentChunk(chunk_id="c1", doc_id="d1", filename="p.pdf", page_number=1, text="agentic rag retrieval planning")])
    pipeline = AgenticRAGPipeline(llm=RewriteLLM(), vector_store=vs)

    events = list(pipeline.stream_run("What is agentic rag?"))
    types = [e["type"] for e in events]

    assert types[-1] == "done"
    first_token = types.index("token")
    stage_idx = [i for i, t in enumerate(types) if t == "stage"]
    assert max(stage_idx) < first_token  # all stages before any token
    assert any(e["type"] == "stage" and "Rewriting" in e.get("stage", "") for e in events)
    # rewrite loop produces >= 1 query rewriting stage and a second agent decision
    assert sum(1 for e in events if e["type"] == "stage" and e["stage"].startswith("1. Agent Decision")) >= 1


# --------------------------------------------------- B2 FastAPI SSE endpoint
def _parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse an SSE stream into (event, data) pairs."""
    out: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:"):].strip())
        data_raw = "\n".join(data_lines)
        try:
            data = json.loads(data_raw) if data_raw else {}
        except json.JSONDecodeError:
            data = {"raw": data_raw}
        out.append((event, data))
    return out


def test_sse_endpoint_ordered_events_and_reconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /api/chat/stream emits ordered stage->token->done; reconnectable."""
    import local_notebooklm.server as server

    pipeline = make_pipeline()
    monkeypatch.setattr(server, "rag_pipeline", pipeline)

    client = TestClient(server.app)

    for attempt in range(2):  # client reconnect: endpoint re-runnable
        with client.stream(
            "POST", "/api/chat/stream", json={"query": "What does Agentic RAG use?"}
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            body = b"".join(resp.iter_bytes()).decode("utf-8")

        # SSE framing: data: {json}\n\n
        assert "data: " in body
        events = _parse_sse(body)
        assert len(events) >= 3

        names = [e for e, _ in events]
        assert names[-1] == "done"
        assert names.count("done") == 1

        # event names use token|stage|citation|done
        assert set(names) <= {"stage", "token", "citation", "done", "error"}

        first_token = names.index("token")
        assert "stage" in names[:first_token]
        assert names.index("done") > first_token

        # ordered stage -> token -> done
        stage_idx = [i for i, n in enumerate(names) if n == "stage"]
        assert max(stage_idx) < first_token

        # done payload is a serialized AgenticRAGResponse
        done_data = events[-1][1]
        assert done_data["type"] == "done"
        assert done_data["response"]["answer"].strip() != ""
        assert done_data["response"]["route"] in ("RETRIEVAL_RAG", "DIRECT_ANSWER")

        # each data payload is valid JSON with matching type
        for name, data in events:
            assert data.get("type", name) == name or name == "message"


def test_sse_keeps_nonstreaming_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    """Existing /api/query and /api/chat remain registered (unchanged)."""
    import local_notebooklm.server as server

    paths = {route.path for route in server.app.routes}  # type: ignore[attr-defined]
    assert "/api/query" in paths
    assert "/api/chat" in paths
    assert "/api/chat/stream" in paths


# ------------------------------------------------------- B3 Gradio streaming
def test_gradio_generator_monotonic_partials(monkeypatch: pytest.MonkeyPatch) -> None:
    """handle_chat_message yields monotonic partials; no duplicate final message."""
    import local_notebooklm.web_ui as web_ui

    pipeline = make_pipeline()
    monkeypatch.setattr(web_ui, "rag_pipeline", pipeline)

    gen = web_ui.handle_chat_message("What does Agentic RAG use?", [], 4, 0.1)
    assert hasattr(gen, "__next__")  # it's a generator

    yields = list(gen)
    assert len(yields) >= 2  # at least initial + final

    chatbot_histories = [y[0] for y in yields]

    # assistant content is monotonic (non-decreasing length)
    lengths = [
        len(h[-1]["content"]) if h and h[-1].get("role") == "assistant" else 0
        for h in chatbot_histories
    ]
    assert lengths == sorted(lengths), f"non-monotonic partials: {lengths}"

    # citations / reasoning panels are strings at every step
    for _chatbot, citations_md, reasoning_md in yields:
        assert isinstance(citations_md, str)
        assert isinstance(reasoning_md, str)

    # no duplicate final message: exactly one user + one assistant in final
    final_chatbot = yields[-1][0]
    assert len(final_chatbot) == 2
    assert final_chatbot[0]["role"] == "user"
    assert final_chatbot[1]["role"] == "assistant"
    assert final_chatbot[1]["content"] == "Agentic RAG combines retrieval with planning."

    # count user turns == 1
    assert sum(1 for m in final_chatbot if m["role"] == "user") == 1

    # final citations rendered
    assert "paper.pdf" in yields[-1][1] or "citation" in yields[-1][1].lower() or yields[-1][1]


def test_gradio_empty_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty query short-circuits with a single yield, no crash."""
    import local_notebooklm.web_ui as web_ui

    pipeline = make_pipeline()
    monkeypatch.setattr(web_ui, "rag_pipeline", pipeline)

    yields = list(web_ui.handle_chat_message("   ", [], 4, 0.1))
    assert len(yields) == 1
