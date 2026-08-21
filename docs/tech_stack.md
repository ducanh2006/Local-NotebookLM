# Technology Stack & Architecture Documentation

This document provides a comprehensive breakdown of the technology stack, architectural layers, frameworks, and optimization techniques implemented in **Local-NotebookLM (Local Agentic RAG)**.

---

## 1. System Architecture Overview

The system is built as a fully offline, privacy-first **Agentic Retrieval-Augmented Generation (RAG)** engine tailored for consumer-grade workstations equipped with NVIDIA RTX GPUs and multi-core CPUs.

```
┌────────────────────────────────────────────────────────┐
│                   User Interface                       │
│     Gradio 4.44.1 (Web UI)  /  FastAPI REST API        │
└───────────────┬────────────────────────▲───────────────┘
                │                        │
┌───────────────▼────────────────────────┴───────────────┐
│               Agentic RAG Engine                       │
│  - Router & Planner                                    │
│  - Query Decomposition                                 │
│  - Document Relevance Grading                          │
│  - Self-Correction & Query Reformulation               │
│  - Grounded Synthesis & Citation Attribution           │
└───────────────┬────────────────────────▲───────────────┘
                │                        │
┌───────────────▼────────────────────────┴───────────────┐
│               Retrieval & Indexing                     │
│  - Hybrid Search: Dense Vector + BM25Okapi Lexical     │
│  - Text Chunking: Hierarchical Recursive Splitter      │
│  - Document Parsers: PDF, DOCX, TXT, Markdown          │
│  - Persistent Atomic Storage (JSON + Numpy)            │
└───────────────┬────────────────────────▲───────────────┘
                │                        │
┌───────────────▼────────────────────────┴───────────────┐
│            Local LLM & Hardware Acceleration           │
│  - Qwen3.8-2B-Q8_0.gguf (Chain-of-Thought reasoning)   │
│  - llama-cpp-python 0.3.35 (CUDA 12.6, MSVC, sm_89)    │
│  - PyTorch 2.6.0 + CUDA (Embeddings & Compute)         │
└────────────────────────────────────────────────────────┘
```

---

## 2. Core Technology Stack Breakdown

### A. Local Inference & LLM Engine
| Technology | Version / Spec | Purpose & Details |
| :--- | :--- | :--- |
| **Model** | `Qwen3.8-2B-Q8_0.gguf` (~2.07 GB) | High-precision 8-bit quantized large language model. Supports deep Chain-of-Thought (CoT) reasoning enclosed within `<think>...</think>` tokens and ChatML prompt templating. |
| **LLM Runtime** | `llama-cpp-python` (v0.3.35) | Native C/C++ inference runtime built with **CUDA 12.6** (`-DGGML_CUDA=on -DGGML_AVX512=off`) using Visual Studio 2022 and NVCC. Offloads all 29 model layers to GPU VRAM for real-time inference. |
| **CoT Parser** | Custom Regex Parser (`local_notebooklm.llm`) | Extracts and separates internal reasoning steps (`<think>...</think>`) from user-facing synthesized answers. |

---

### B. Document Ingestion & Chunking
| Technology | Package / Standard | Purpose & Details |
| :--- | :--- | :--- |
| **PDF Extraction** | `pypdf` (v5.1.0) | High-throughput local PDF parser with page-level text extraction and metadata tracking. |
| **DOCX Extraction** | `python-docx` (v1.1.2) | Structured Word document parser with paragraph and heading extraction. |
| **Markdown & TXT** | Standard Library (`pathlib`, UTF-8) | Clean text and markdown extraction preserving document layout. |
| **Recursive Chunker** | `RecursiveChunker` (`local_notebooklm.chunking`) | Multi-level hierarchical text splitting across natural boundaries (`\n\n` $\to$ `\n` $\to$ `. ` $\to$ ` `). Enforces token/character overlap and attaches document/page metadata to every chunk. |

---

### C. Embeddings & Hybrid Vector Store
| Technology | Component | Purpose & Details |
| :--- | :--- | :--- |
| **Dense Embeddings** | `SentenceTransformers` (`all-MiniLM-L6-v2`) / Hashed Dense Fallback | 384-dimensional dense semantic representation for semantic similarity matching. |
| **Sparse Lexical Search** | `BM25Ranker` (`BM25Okapi`) | Term-frequency inverse-document-frequency ranking with document length normalization for exact keyword and entity recall. |
| **Hybrid Fusion** | Linear Combination (`VectorStore`) | Computes $S_{\text{hybrid}} = w_{\text{dense}} \cdot S_{\text{dense}} + w_{\text{sparse}} \cdot S_{\text{sparse}}$ to achieve high precision and recall. |
| **Atomic Persistence** | `atomic_save` (`local_notebooklm.vector_store`) | Atomic disk writes via temporary staging files (`tempfile` + `os.replace`) to guarantee index integrity against crash or interruption. |

---

### D. Agentic Reasoning & Reflection (RAG Pipeline)
| Module / Pattern | Implementation | Theoretical Basis |
| :--- | :--- | :--- |
| **Query Routing** | `route_query` | Dynamic classification (`DIRECT_ANSWER`, `SINGLE_STEP_RAG`, `MULTI_STEP_RAG`, `SUMMARIZATION`) using heuristic filters and zero-shot LLM intent routing. |
| **Query Decomposition** | `decompose_query` | Breaks down compound or multi-aspect questions into individual sub-queries executed across retrieval iterations. |
| **Document Grading** | `grade_documents` | Self-reflection mechanism where the LLM grades candidate chunks as `RELEVANT` or `IRRELEVANT` prior to synthesis. |
| **Query Reformulation** | `reformulate_query` | Automatically generates alternative keywords and rewrites queries if retrieved context is insufficient. |
| **Citation Grounding** | `[Source: filename, Page X]` | Strict prompt constraints ensuring answers are strictly derived from source documents with verifiable inline attributions. |

---

### E. Backend, API & Web Interfaces
| Technology | Version | Purpose & Details |
| :--- | :--- | :--- |
| **FastAPI** | `0.115.6` | Asynchronous RESTful API backend exposing endpoints for document ingestion, deletion, vector database maintenance, single-step queries, and multi-turn chat. |
| **Uvicorn** | `0.34.0` | High-performance ASGI web server. |
| **Pydantic** | `v2` (`pydantic.BaseModel`) | Strict type validation, serialization, and schema validation for all API inputs, outputs, chunk metadata, and reasoning steps. |
| **Gradio** | `4.44.1` | Modern interactive web UI featuring a 3-tab layout: Document Ingestion Manager, Agentic Chatbot with CoT Reasoning Inspector & Source Citations, and System Diagnostics. |

---

### F. Testing & Quality Assurance
| Technology | Framework | Scope |
| :--- | :--- | :--- |
| **pytest** | `9.1.1` | Automated test suite verifying document parsing, chunking logic, vector database operations, LLM inference, routing heuristics, FastAPI endpoints, and end-to-end PDF Agentic RAG. |
| **anyio** | `4.14.2` | Asynchronous test harness for FastAPI and async endpoints. |

---

## 3. Hardware Optimization Profile

The stack has been explicitly configured to leverage host hardware capabilities:

| Hardware Resource | Specification | Optimization Technique Applied |
| :--- | :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4060 (8 GB GDDR6) | Native CUDA compilation (`sm_89`), `n_gpu_layers=-1` (100% offload to VRAM), `f16` KV cache memory management. |
| **CPU** | Intel Core i7-13700HX (16 Cores / 24 Threads) | `n_threads=8` for balanced parallel decoding; AVX2 / FMA instruction set enabled; AVX-512 explicitly disabled to eliminate `0xc000001d` illegal instruction crashes. |
| **RAM** | 16 GB DDR5 4800 MT/s | In-memory hybrid index cache with low-overhead numpy float32 arrays and sparse index structures. |
| **Storage** | NVMe SSD | Atomic JSON + NumPy binary vector serialization (`data/vector_store/`). |

---

## 4. Directory & Module Reference

```text
Local-NotebookLM/
├── local_notebooklm/
│   ├── config.py             # Global hardware, model, and retrieval settings
│   ├── llm.py                # Local LLM wrapper with CoT extraction and ChatML
│   ├── embeddings.py         # Dense embedding engine and BM25 ranker
│   ├── chunking.py           # Recursive text chunker with metadata propagation
│   ├── document_loader.py    # Multi-format document parser (PDF, DOCX, TXT, MD)
│   ├── vector_store.py       # Hybrid dense + BM25 vector database with atomic save
│   ├── agent.py              # Agentic RAG pipeline (Routing, Grading, Reflection)
│   ├── server.py             # FastAPI REST server
│   └── web_ui.py             # Gradio web interface
├── tests/
│   ├── test_document_loader.py
│   ├── test_chunking.py
│   ├── test_vector_store.py
│   ├── test_agent.py
│   ├── test_server.py
│   ├── test_model_inference.py
│   └── test_e2e_agentic_rag.py
├── docs/
│   ├── agentic_rag_2501.09136v4.md
│   ├── system_hardware_specifications.md
│   └── tech_stack.md
└── requirements.txt
```
