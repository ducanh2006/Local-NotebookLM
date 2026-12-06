"""Interactive Gradio Web UI for Local Agentic Document RAG."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any, Generator, Optional
import gradio as gr
import pandas as pd

from local_notebooklm.agent import AgenticRAGPipeline, Citation, ReasoningStep
from local_notebooklm.chunking import RecursiveChunker
from local_notebooklm.config import config
from local_notebooklm.document_loader import DocumentLoader
from local_notebooklm.vector_store import get_vector_store

logger = logging.getLogger("local_notebooklm.web_ui")

# Global instances
vector_store = get_vector_store()
chunker = RecursiveChunker()
rag_pipeline = AgenticRAGPipeline(vector_store=vector_store)

# Streaming UI smoothness: throttle rerenders (~50ms) and batch every N tokens.
STREAM_THROTTLE_SECONDS = 0.05
STREAM_TOKEN_BATCH = 8


def format_citations_markdown(citations: list[Citation]) -> str:
    """Format citation objects into clean markdown with clickable cards."""
    if not citations:
        return "*No document sources were cited for this query.*"

    md = "### 📚 Grounded Document Citations\n\n"
    for i, cite in enumerate(citations, start=1):
        page_str = f" | **Page:** {cite.page_number}" if cite.page_number else ""
        section_str = (
            f" | **Section:** {cite.section_title}" if cite.section_title else ""
        )
        md += (
            f"> **[{i}] {cite.filename}**{page_str}{section_str}  \n"
            f"> *Relevance Score:* `{cite.relevance_score:.2f}`  \n"
            f"> *Excerpt:* \"{cite.excerpt.strip()}\"\n\n"
        )
    return md


def format_reasoning_trace(
    steps: list[ReasoningStep],
    cot_thinking: str,
) -> str:
    """Format step-by-step agentic reasoning trace for UI inspection."""
    md = "### 🧠 Agentic Reasoning & Decision Trace\n\n"

    for step in steps:
        md += f"#### 🔹 {step.stage}\n"
        for key, val in step.details.items():
            if isinstance(val, list):
                if val and isinstance(val[0], dict):
                    md += f"- **{key.replace('_', ' ').title()}:**\n"
                    for item in val:
                        fname = item.get("filename", "")
                        pg = f" (p.{item.get('page_number')})" if item.get("page_number") else ""
                        score = item.get("score", "")
                        rel = "✅ Relevant" if item.get("relevant") else "❌ Filtered out"
                        md += f"  - `{fname}{pg}`: {rel} [Score: {score}]\n"
                else:
                    md += f"- **{key.replace('_', ' ').title()}:** {', '.join(str(v) for v in val)}\n"
            else:
                md += f"- **{key.replace('_', ' ').title()}:** `{val}`\n"

        if step.thought:
            md += f"\n> **Internal Thought:**  \n> *{step.thought.strip()}*\n"
        md += "\n"

    if cot_thinking:
        md += f"#### 💭 Deep Chain-of-Thought Reasoning\n```text\n{cot_thinking.strip()}\n```\n"

    return md


def get_documents_dataframe() -> pd.DataFrame:
    """Return indexed documents formatted as a pandas DataFrame."""
    docs = vector_store.list_documents()
    if not docs:
        return pd.DataFrame(
            columns=["Doc ID", "Filename", "Total Chunks", "Pages Indexed"]
        )

    data = []
    for doc in docs:
        data.append(
            {
                "Doc ID": doc["doc_id"],
                "Filename": doc["filename"],
                "Total Chunks": doc["total_chunks"],
                "Pages Indexed": doc["page_count"],
            }
        )
    return pd.DataFrame(data)


def handle_document_upload(files: list[Any]) -> tuple[str, pd.DataFrame]:
    """Handle multi-document upload, parsing, chunking, and vector indexing."""
    if not files:
        return "⚠️ No files were selected.", get_documents_dataframe()

    indexed_count = 0
    total_chunks_added = 0
    messages: list[str] = []

    config.docs_dir.mkdir(parents=True, exist_ok=True)

    for file_obj in files:
        try:
            file_path = Path(file_obj.name if hasattr(file_obj, "name") else file_obj)
            parsed_doc = DocumentLoader.load_document(file_path)
            chunks = chunker.chunk_document(parsed_doc)

            if chunks:
                vector_store.add_chunks(chunks)
                indexed_count += 1
                total_chunks_added += len(chunks)
                messages.append(
                    f"✅ **{file_path.name}**: Indexed {len(chunks)} chunks ({parsed_doc.total_pages} pages)."
                )
            else:
                messages.append(f"⚠️ **{file_path.name}**: No text extracted.")
        except Exception as exc:
            logger.error("Upload processing failed: %s", exc)
            messages.append(f"❌ **{getattr(file_obj, 'name', 'file')}**: {exc}")

    status_msg = (
        f"**Uploaded & Indexed {indexed_count} file(s) ({total_chunks_added} chunks total):**\n\n"
        + "\n".join(messages)
    )
    return status_msg, get_documents_dataframe()


def handle_clear_library() -> tuple[str, pd.DataFrame]:
    """Clear all indexed documents and vector index."""
    vector_store.clear()
    return "🗑️ Document library and vector index cleared successfully.", get_documents_dataframe()


def handle_chat_message(
    user_query: str,
    chat_history: list[Any],
    top_k: int,
    min_score: float,
) -> Generator[tuple[list[dict[str, str]], str, str], None, None]:
    """Execute Agentic RAG as a *streaming generator*.

    Gradio renders generator functions over its own SSE channel. We yield
    incremental ``(chatbot_partial, citations_partial, reasoning_partial)``
    states as stage events arrive and answer tokens stream in, throttled to
    ~50ms / N-token batches for smooth rendering. The final yield contains the
    complete answer + citations + reasoning; no duplicate final message.
    """
    if chat_history is None:
        chat_history = []

    # Convert chat history for pipeline (supports both Gradio 6 dicts and legacy tuples)
    pipeline_history: list[dict[str, str]] = []
    converted_history: list[dict[str, str]] = []
    for item in chat_history:
        if isinstance(item, dict):
            r = str(item.get("role", "user"))
            c = str(item.get("content", ""))
            pipeline_history.append({"role": r, "content": c})
            converted_history.append({"role": r, "content": c})
        elif hasattr(item, "role") and hasattr(item, "content"):
            r = str(getattr(item, "role"))
            c = str(getattr(item, "content"))
            pipeline_history.append({"role": r, "content": c})
            converted_history.append({"role": r, "content": c})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            u, b = item
            if u:
                pipeline_history.append({"role": "user", "content": str(u)})
                converted_history.append({"role": "user", "content": str(u)})
            if b:
                pipeline_history.append({"role": "assistant", "content": str(b)})
                converted_history.append({"role": "assistant", "content": str(b)})

    if not user_query.strip():
        yield converted_history, "", ""
        return

    # Temporary configuration override for user session
    config.top_k = int(top_k)
    config.min_relevance_score = float(min_score)

    # Build the in-progress dialogue: user turn + streaming assistant placeholder.
    converted_history.append({"role": "user", "content": user_query})
    converted_history.append({"role": "assistant", "content": ""})
    assistant_idx = len(converted_history) - 1

    answer_parts: list[str] = []
    reasoning_steps: list[ReasoningStep] = []
    cot_thinking = ""
    citations: list[Citation] = []

    def current_citations_md() -> str:
        return format_citations_markdown(citations)

    def current_reasoning_md() -> str:
        return format_reasoning_trace(reasoning_steps, cot_thinking)

    # Emit an initial "thinking" state immediately.
    yield converted_history, current_citations_md(), current_reasoning_md()

    # Throttle bookkeeping
    last_emit = time.monotonic()
    tokens_since_emit = 0

    def should_emit(force: bool = False) -> bool:
        nonlocal last_emit, tokens_since_emit
        if force:
            last_emit = time.monotonic()
            tokens_since_emit = 0
            return True
        now = time.monotonic()
        if (
            tokens_since_emit >= STREAM_TOKEN_BATCH
            or (now - last_emit) >= STREAM_THROTTLE_SECONDS
        ):
            last_emit = now
            tokens_since_emit = 0
            return True
        return False

    try:
        for event in rag_pipeline.stream_run(
            query=user_query,
            chat_history=pipeline_history,
        ):
            etype = event.get("type")

            if etype == "stage":
                step = ReasoningStep(
                    stage=event.get("stage", ""),
                    details=event.get("details") or {},
                    thought=event.get("thought"),
                )
                reasoning_steps.append(step)
                # Stages are infrequent; always emit so the reasoning trace fills in live.
                yield (
                    converted_history,
                    current_citations_md(),
                    current_reasoning_md(),
                )

            elif etype == "token":
                answer_parts.append(event.get("content", ""))
                converted_history[assistant_idx]["content"] = "".join(answer_parts)
                tokens_since_emit += 1
                if should_emit():
                    yield (
                        converted_history,
                        current_citations_md(),
                        current_reasoning_md(),
                    )

            elif etype == "citation":
                citations.append(
                    Citation(
                        doc_id=event.get("doc_id", ""),
                        filename=event.get("filename", ""),
                        page_number=event.get("page_number"),
                        section_title=event.get("section_title"),
                        chunk_id=event.get("chunk_id", ""),
                        excerpt=event.get("excerpt", ""),
                        relevance_score=event.get("relevance_score", 0.0),
                    )
                )
                # Citations update in parallel with the answer; always emit.
                yield (
                    converted_history,
                    current_citations_md(),
                    current_reasoning_md(),
                )

            elif etype == "done":
                response = event.get("response")
                if response is not None:
                    converted_history[assistant_idx]["content"] = response.answer
                    citations = list(response.citations)
                    reasoning_steps = list(response.reasoning_steps)
                    cot_thinking = response.cot_thinking
                else:
                    converted_history[assistant_idx]["content"] = "".join(answer_parts)

            elif etype == "error":
                converted_history[assistant_idx]["content"] = (
                    f"⚠️ An error occurred while processing your query: {event.get('message', '')}"
                )

        # Final single emit (no duplicate final message).
        yield (
            converted_history,
            current_citations_md(),
            current_reasoning_md(),
        )
    except Exception as exc:
        logger.error("Chat error: %s", exc)
        converted_history[assistant_idx]["content"] = (
            f"⚠️ An error occurred while processing your query: {exc}"
        )
        yield converted_history, current_citations_md(), f"❌ Error: {exc}"


def build_gradio_ui() -> gr.Blocks:
    """Build modern Gradio interface for Local Agentic RAG."""
    custom_css = """
    .gradio-container { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
    .status-badge { padding: 4px 10px; border-radius: 6px; background: #e0f2fe; color: #0369a1; font-weight: 600; font-size: 0.9em; }
    """

    with gr.Blocks(title="Local Agentic RAG") as app:
        gr.Markdown(
            f"""
            # 🚀 Local Agentic RAG (Document-Centric)
            **Fully Offline Intelligent Document Assistant** powered by your local GGUF LLM (`{config.model_path.name}`), optional CUDA GPU acceleration, multi-hop retrieval, self-correction, and grounded source citations.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📂 Document Ingestion & Knowledge Base")
                file_uploader = gr.File(
                    label="Upload Documents (PDF, Markdown, TXT, DOCX)",
                    file_count="multiple",
                    file_types=[".pdf", ".md", ".txt", ".docx"],
                )
                with gr.Row():
                    upload_btn = gr.Button("📥 Index Documents", variant="primary")
                    clear_btn = gr.Button("🗑️ Clear Library", variant="stop")

                upload_status = gr.Markdown("Ready to ingest documents.")
                docs_table = gr.Dataframe(
                    value=get_documents_dataframe(),
                    label="Indexed Documents Library",
                    interactive=False,
                    wrap=True,
                )

                gr.Markdown("### ⚙️ Engine Parameters")
                top_k_slider = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=config.top_k,
                    step=1,
                    label="Top-K Chunks per Subquery",
                )
                min_score_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=config.min_relevance_score,
                    step=0.05,
                    label="Min Relevance Threshold (Grading)",
                )

            with gr.Column(scale=2):
                gr.Markdown("### 💬 Agentic RAG Chat")
                chatbot = gr.Chatbot(
                    label="Conversation",
                    height=520,
                )

                with gr.Row():
                    query_input = gr.Textbox(
                        label="Ask a question about your documents...",
                        placeholder="e.g. Summarize the key findings, or compare methodology in Section 2 vs Section 4",
                        lines=2,
                        scale=5,
                    )
                    send_btn = gr.Button("🚀 Submit", variant="primary", scale=1)

                with gr.Accordion("🔍 Agent Reasoning & Verification Trace", open=True):
                    reasoning_display = gr.Markdown(
                        "*Submit a query to inspect the agent's routing, decomposition, retrieval passes, and grading.*"
                    )

                with gr.Accordion("📚 Grounded Source Citations", open=True):
                    citations_display = gr.Markdown(
                        "*Source citations with exact page numbers and quotes will appear here.*"
                    )

        # Event Bindings
        file_uploader.upload(
            fn=handle_document_upload,
            inputs=[file_uploader],
            outputs=[upload_status, docs_table],
        )

        upload_btn.click(
            fn=handle_document_upload,
            inputs=[file_uploader],
            outputs=[upload_status, docs_table],
        )

        clear_btn.click(
            fn=handle_clear_library,
            inputs=[],
            outputs=[upload_status, docs_table],
        )

        send_btn.click(
            fn=handle_chat_message,
            inputs=[query_input, chatbot, top_k_slider, min_score_slider],
            outputs=[chatbot, citations_display, reasoning_display],
        ).then(lambda: "", outputs=[query_input])

        query_input.submit(
            fn=handle_chat_message,
            inputs=[query_input, chatbot, top_k_slider, min_score_slider],
            outputs=[chatbot, citations_display, reasoning_display],
        ).then(lambda: "", outputs=[query_input])

    return app


def main() -> None:
    """Launch the Gradio Web application."""
    parser = argparse.ArgumentParser(description="Run Local Agentic RAG Web UI")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    parser.add_argument("--share", action="store_true", help="Create public share link")
    args = parser.parse_args()

    app = build_gradio_ui()
    app.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()