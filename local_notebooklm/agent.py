"""Agentic RAG Engine implementing Router, Decomposer, Grader, and Grounded Generator."""

from __future__ import annotations

from enum import Enum
import json
import logging
import re
from typing import Any, Optional
from pydantic import BaseModel, Field

from local_notebooklm.config import config
from local_notebooklm.llm import LLMResponse, LocalLLM
from local_notebooklm.vector_store import DocumentChunk, SearchResult, VectorStore

logger = logging.getLogger("local_notebooklm.agent")


class QueryRoute(str, Enum):
    """Routing classifications for user queries."""

    DIRECT_ANSWER = "DIRECT_ANSWER"
    SINGLE_STEP_RAG = "SINGLE_STEP_RAG"
    MULTI_STEP_RAG = "MULTI_STEP_RAG"
    SUMMARIZATION = "SUMMARIZATION"


class Citation(BaseModel):
    """Source citation item referencing document and page location."""

    doc_id: str
    filename: str
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    chunk_id: str
    excerpt: str
    relevance_score: float = 0.0


class ReasoningStep(BaseModel):
    """Step in the agent's decision-making and execution trace."""

    stage: str = Field(description="Name of the pipeline stage.")
    details: dict[str, Any] = Field(
        default_factory=dict, description="Structured parameters and outputs of stage."
    )
    thought: Optional[str] = Field(
        default=None, description="LLM chain-of-thought at this stage."
    )


class AgenticRAGResponse(BaseModel):
    """Final comprehensive response from the Agentic RAG pipeline."""

    query: str
    route: QueryRoute
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    reasoning_steps: list[ReasoningStep] = Field(default_factory=list)
    cot_thinking: str = ""
    retrieved_count: int = 0
    graded_count: int = 0


class AgenticRAGPipeline:
    """End-to-end Agentic RAG workflow orchestrator."""

    def __init__(
        self,
        llm: Optional[LocalLLM] = None,
        vector_store: Optional[VectorStore] = None,
    ) -> None:
        self.llm = llm or LocalLLM.get_instance()
        self.vector_store = vector_store or VectorStore.get_instance()

    def route_query(
        self,
        query: str,
        chat_history: Optional[list[dict[str, str]]] = None,
        has_documents: bool = True,
    ) -> tuple[QueryRoute, str, str]:
        """Classify user query into appropriate execution route."""
        if not has_documents:
            return (
                QueryRoute.DIRECT_ANSWER,
                "No documents uploaded to index. Defaulting to direct LLM answer.",
                "",
            )

        # Fast heuristic checks for common patterns
        lower_q = query.lower().strip()
        greetings = {
            "hello",
            "hi",
            "hey",
            "who are you",
            "what can you do",
            "thanks",
            "thank you",
            "good morning",
            "good afternoon",
            "good evening",
        }
        if lower_q in greetings or (len(lower_q.split()) <= 2 and lower_q in greetings):
            return (
                QueryRoute.DIRECT_ANSWER,
                "Standard conversational greeting detected.",
                "",
            )

        if any(
            w in lower_q
            for w in [
                "summarize",
                "summary",
                "overview",
                "tldr",
                "synopsis",
                "how many",
                "how much",
                "count",
                "number of",
                "list all",
                "all questions",
                "all chapters",
                "table of content",
                "table of contents",
                "mục lục",
                "bao nhiêu",
                "tổng số",
                "danh sách",
            ]
        ):
            return (
                QueryRoute.SUMMARIZATION,
                "Document structure, counting, or summarization intent identified.",
                "",
            )

        # Multi-part / comparative queries
        if (
            len(query.split()) > 10
            and any(w in lower_q for w in ["compare", "difference", "vs", "versus", "both", "relationship"])
        ):
            return (
                QueryRoute.MULTI_STEP_RAG,
                "Comparative multi-hop query structure detected.",
                "",
            )

        # LLM-based intelligent routing
        router_prompt = f"""You are an expert Query Router for a Document Retrieval-Augmented Generation (RAG) system.
Knowledge base has active documents.

Categories:
- DIRECT_ANSWER: ONLY for pure chit-chat, greetings, or conversational pleasantries.
- MULTI_STEP_RAG: Multi-part questions, comparative questions, or complex queries needing multiple retrieval searches.
- SUMMARIZATION: Requests to summarize, outline, or get an overview of the document(s).
- SINGLE_STEP_RAG: ANY question asking about facts, methods, topics, concepts, data, or content from the documents.

Query: "{query}"

Respond strictly with valid JSON:
{{"route": "SINGLE_STEP_RAG" | "MULTI_STEP_RAG" | "SUMMARIZATION" | "DIRECT_ANSWER", "reason": "brief rationale"}}
"""
        try:
            resp = self.llm.generate(
                prompt=router_prompt,
                system_prompt="You are a query classification router. Output only valid JSON.",
                temperature=0.0,
                max_tokens=150,
            )
            match = re.search(
                r'"route"\s*:\s*"([A-Z_]+)"', resp.content or resp.raw_text
            )
            if match:
                route_str = match.group(1)
                for r in QueryRoute:
                    if r.value == route_str:
                        return r, f"LLM classified as {r.value}", resp.thought

            # Fallback to SINGLE_STEP_RAG when documents exist
            return (
                QueryRoute.SINGLE_STEP_RAG,
                "Document lookup question.",
                resp.thought,
            )
        except Exception as exc:
            logger.warning(
                "Router classification failed (%s), defaulting to SINGLE_STEP_RAG", exc
            )
            return QueryRoute.SINGLE_STEP_RAG, "Fallback default route.", ""

    def decompose_query(
        self,
        query: str,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> tuple[list[str], str]:
        """Decompose or rewrite complex user queries into discrete search sub-queries."""
        prompt = f"""You are an expert search query planner.
Decompose the following complex question into 2 to {config.max_subqueries} targeted, self-contained search sub-queries to retrieve all necessary evidence from a document knowledge base.

User Question: "{query}"

Respond strictly in valid JSON format:
{{"subqueries": ["subquery 1", "subquery 2"]}}
"""
        try:
            resp = self.llm.generate(
                prompt=prompt,
                system_prompt="You are a search query planner. Output only valid JSON.",
                temperature=0.1,
                max_tokens=250,
            )
            # Try to extract JSON list
            match = re.search(r'\[\s*"[^"]+"\s*(?:,\s*"[^"]+"\s*)*\]', resp.content or resp.raw_text)
            if match:
                subqueries = json.loads(match.group(0))
                if isinstance(subqueries, list) and subqueries:
                    return [str(q).strip() for q in subqueries[: config.max_subqueries]], resp.thought

            # Fallback
            return [query], resp.thought
        except Exception as exc:
            logger.warning("Decomposition failed: %s", exc)
            return [query], ""

    def retrieve_chunks(
        self,
        queries: list[str],
        top_k_per_query: int = 4,
        doc_id_filter: Optional[str] = None,
        include_overview: bool = False,
    ) -> list[DocumentChunk]:
        """Retrieve candidate chunks for queries and deduplicate."""
        chunk_map: dict[str, DocumentChunk] = {}

        # If overview/summarization is requested, always include initial TOC/page 1-2 chunks
        if include_overview and self.vector_store.chunks:
            for c in self.vector_store.chunks:
                if doc_id_filter and c.doc_id != doc_id_filter:
                    continue
                # Pick introductory / TOC chunks from beginning of document
                if (c.page_number and c.page_number <= 2) or ("c000" in c.chunk_id):
                    chunk_map[c.chunk_id] = c.model_copy(deep=True)
                    chunk_map[c.chunk_id].score = max(chunk_map[c.chunk_id].score, 0.2)
                if len(chunk_map) >= 8:
                    break

        for q in queries:
            results = self.vector_store.search(
                query=q,
                top_k=top_k_per_query,
                doc_id_filter=doc_id_filter,
            )
            for res in results:
                cid = res.chunk.chunk_id
                if cid not in chunk_map or res.combined_score > chunk_map[cid].score:
                    chunk_map[cid] = res.chunk

        # Sort by relevance score
        sorted_chunks = sorted(
            chunk_map.values(), key=lambda c: c.score, reverse=True
        )
        max_limit = (config.top_k * 3) if include_overview else (config.top_k * 2)
        return sorted_chunks[:max_limit]

    def grade_documents(
        self,
        query: str,
        chunks: list[DocumentChunk],
    ) -> tuple[list[DocumentChunk], list[dict[str, Any]], str]:
        """Self-reflect and grade retrieved chunks for relevance to the query."""
        if not chunks:
            return [], [], ""

        graded_chunks: list[DocumentChunk] = []
        evaluations: list[dict[str, Any]] = []
        all_thoughts: list[str] = []

        for chunk in chunks:
            # Check score threshold first
            if chunk.score >= config.min_relevance_score:
                graded_chunks.append(chunk)
                evaluations.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "filename": chunk.filename,
                        "page_number": chunk.page_number,
                        "relevant": True,
                        "score": round(chunk.score, 3),
                    }
                )
            else:
                evaluations.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "filename": chunk.filename,
                        "page_number": chunk.page_number,
                        "relevant": False,
                        "score": round(chunk.score, 3),
                        "reason": "Below minimum relevance score threshold",
                    }
                )

        # Graceful fallback: If no chunks met strict threshold but candidate chunks exist
        if not graded_chunks and chunks:
            top_candidates = [c for c in chunks if c.score >= 0.0]
            if top_candidates:
                top_candidates.sort(key=lambda c: c.score, reverse=True)
                # Keep top candidate chunks up to top_k * 2 so LLM is not starved of context
                graded_chunks = top_candidates[: max(config.top_k, 6)]
                all_thoughts.append(
                    f"Selected top {len(graded_chunks)} candidate chunks (max score={graded_chunks[0].score:.3f}) for context."
                )

        return graded_chunks, evaluations, "\n".join(all_thoughts)

    def generate_grounded_answer(
        self,
        query: str,
        graded_chunks: list[DocumentChunk],
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> tuple[str, list[Citation], str]:
        """Synthesize response strictly grounded in context with inline citations."""
        if not graded_chunks:
            return (
                "I could not find sufficient relevant information in the uploaded "
                "documents to answer your question accurately. Please verify your "
                "query or upload additional relevant documents.",
                [],
                "No relevant document chunks survived grading.",
            )

        # Build context block
        context_blocks: list[str] = []
        citations_map: dict[str, Citation] = {}

        for i, chunk in enumerate(graded_chunks, start=1):
            page_info = f", Page {chunk.page_number}" if chunk.page_number else ""
            header = f"[Source #{i}: {chunk.filename}{page_info}]"
            context_blocks.append(f"{header}\n{chunk.text.strip()}")

            citations_map[chunk.chunk_id] = Citation(
                doc_id=chunk.doc_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                chunk_id=chunk.chunk_id,
                excerpt=chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text,
                relevance_score=chunk.score,
            )

        full_context = "\n\n---\n\n".join(context_blocks)

        system_prompt = (
            "You are an expert Document Intelligence Assistant powered by Agentic RAG.\n"
            "INSTRUCTIONS:\n"
            "1. Answer the user's question using ONLY the facts directly provided in the context below.\n"
            "2. Whenever stating a fact or claim, cite the source in brackets, e.g., [Source: filename.pdf, Page 2].\n"
            "3. If the context does not contain enough information, clearly state what is missing.\n"
            "4. Do NOT hallucinate or assume facts not present in the sources."
        )

        user_prompt = f"""CONTEXT FROM DOCUMENTS:
{full_context}

USER QUESTION:
{query}

Provide a well-structured, comprehensive answer with precise source citations."""

        resp = self.llm.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            chat_history=chat_history,
            temperature=0.2,
            max_tokens=1024,
        )

        # Collect citations in order
        citations = list(citations_map.values())
        return resp.content, citations, resp.thought

    def run(
        self,
        query: str,
        chat_history: Optional[list[dict[str, str]]] = None,
        doc_id_filter: Optional[str] = None,
    ) -> AgenticRAGResponse:
        """Execute full Agentic RAG workflow with routing, reflection, and citations."""
        reasoning_steps: list[ReasoningStep] = []
        all_cot_thoughts: list[str] = []

        # Check document index status
        docs_indexed = self.vector_store.list_documents()
        has_documents = len(docs_indexed) > 0

        # Step 1: Query Routing
        route, route_reason, route_thought = self.route_query(
            query=query,
            chat_history=chat_history,
            has_documents=has_documents,
        )
        if route_thought:
            all_cot_thoughts.append(f"[Router Thought]\n{route_thought}")

        reasoning_steps.append(
            ReasoningStep(
                stage="1. Query Routing",
                details={
                    "selected_route": route.value,
                    "reason": route_reason,
                    "indexed_documents_count": len(docs_indexed),
                },
                thought=route_thought,
            )
        )

        # Branch: DIRECT_ANSWER
        if route == QueryRoute.DIRECT_ANSWER:
            direct_resp = self.llm.generate(
                prompt=query,
                system_prompt="You are a helpful and polite AI assistant. Answer the user's conversational message directly.",
                chat_history=chat_history,
                temperature=0.7,
            )
            if direct_resp.thought:
                all_cot_thoughts.append(f"[Direct Answer Thought]\n{direct_resp.thought}")

            return AgenticRAGResponse(
                query=query,
                route=route,
                answer=direct_resp.content,
                citations=[],
                reasoning_steps=reasoning_steps,
                cot_thinking="\n\n".join(all_cot_thoughts),
                retrieved_count=0,
                graded_count=0,
            )

        # Step 2: Query Decomposition / Rewriting
        queries = [query]
        if route == QueryRoute.MULTI_STEP_RAG:
            subqueries, decomp_thought = self.decompose_query(
                query=query, chat_history=chat_history
            )
            if decomp_thought:
                all_cot_thoughts.append(f"[Decomposition Thought]\n{decomp_thought}")
            queries = subqueries
            reasoning_steps.append(
                ReasoningStep(
                    stage="2. Query Decomposition",
                    details={"decomposed_subqueries": queries},
                    thought=decomp_thought,
                )
            )
        elif route == QueryRoute.SUMMARIZATION:
            queries = [
                query,
                "mục lục danh sách câu hỏi table of contents overview",
                "tóm tắt danh mục các phần câu hỏi",
            ]
            reasoning_steps.append(
                ReasoningStep(
                    stage="2. Summarization Planning",
                    details={
                        "strategy": "Broad hierarchical retrieval & Table of Contents extraction",
                        "overview_queries": queries,
                    },
                )
            )

        # Step 3: Multi-Hop Retrieval & Self-Correction Loop
        retrieval_hop = 1
        graded_chunks: list[DocumentChunk] = []
        raw_chunks: list[DocumentChunk] = []
        is_summary = (route == QueryRoute.SUMMARIZATION)

        while retrieval_hop <= config.max_retrieval_hops:
            raw_chunks = self.retrieve_chunks(
                queries=queries,
                top_k_per_query=max(config.top_k, 6 if is_summary else config.top_k),
                doc_id_filter=doc_id_filter,
                include_overview=is_summary,
            )

            # Step 4: Document Grading & Reflection
            graded_chunks, evals, grade_thought = self.grade_documents(
                query=query, chunks=raw_chunks
            )
            if grade_thought:
                all_cot_thoughts.append(f"[Grading Thought]\n{grade_thought}")

            reasoning_steps.append(
                ReasoningStep(
                    stage=f"3. Retrieval & Grading (Pass {retrieval_hop})",
                    details={
                        "queries_executed": queries,
                        "retrieved_candidates": len(raw_chunks),
                        "passed_grading": len(graded_chunks),
                        "evaluations": evals,
                    },
                    thought=grade_thought,
                )
            )

            if graded_chunks or retrieval_hop >= config.max_retrieval_hops:
                break

            # Self-Correction: If 0 chunks passed grading on pass 1, reformulate query
            logger.info("Zero chunks passed grading. Triggering query self-correction.")
            reform_prompt = (
                f"The previous search queries {queries} failed to find relevant information "
                f"for the user question: '{query}'. Generate 2 alternative, broader search keywords."
            )
            reform_resp = self.llm.generate(
                prompt=reform_prompt,
                system_prompt="Output only 2 comma-separated search query variations.",
                temperature=0.3,
                max_tokens=80,
            )
            new_queries = [
                q.strip()
                for q in (reform_resp.content or "").split(",")
                if q.strip()
            ]
            queries = new_queries if new_queries else [query]
            retrieval_hop += 1

        # Step 5: Grounded Answer Synthesis & Source Citation
        answer, citations, synth_thought = self.generate_grounded_answer(
            query=query,
            graded_chunks=graded_chunks,
            chat_history=chat_history,
        )
        if synth_thought:
            all_cot_thoughts.append(f"[Synthesis Thought]\n{synth_thought}")

        reasoning_steps.append(
            ReasoningStep(
                stage="4. Grounded Synthesis & Citations",
                details={
                    "citations_generated": len(citations),
                    "context_chunks_used": len(graded_chunks),
                },
                thought=synth_thought,
            )
        )

        return AgenticRAGResponse(
            query=query,
            route=route,
            answer=answer,
            citations=citations,
            reasoning_steps=reasoning_steps,
            cot_thinking="\n\n".join(all_cot_thoughts),
            retrieved_count=len(raw_chunks),
            graded_count=len(graded_chunks),
        )
