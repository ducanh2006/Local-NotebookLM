# Local-NotebookLM: Agentic Document RAG

![logo](logo.jpeg)

A production-grade, 100% offline **Agentic Retrieval-Augmented Generation (RAG)** system powered by local LLMs (`Qwen3.8-2B-Q8_0.gguf` via `llama.cpp` / CUDA GPU acceleration), multi-format document ingestion, intelligent hierarchical chunking, vector indexing, multi-step iterative retrieval, self-reflection/grading, and grounded source citations.

---

## 🚀 Key Features

- **Agentic Decision Architecture:**
  - **Query Router:** Classifies user intent into direct answering, single-hop lookup, multi-hop decomposition, or summarization.
  - **Query Decomposition & Rewriting:** Breaks complex queries into discrete sub-queries for comprehensive multi-aspect retrieval.
  - **Document Grading & Self-Correction:** Reflects on retrieved chunk relevance before generation and triggers re-retrieval if context is insufficient.
  - **Grounded Generation & Source Citations:** Generates answers strictly grounded in document context with exact file and page citations (`[Source: paper.pdf, Page 3]`).
  - **Deep Chain-of-Thought (CoT):** Captures `<think>...</think>` reasoning trajectories and displays step-by-step agent decisions.
- **Offline & Private:** Runs entirely on local hardware with zero external API calls or telemetry.
- **Hardware Acceleration:** CUDA layer offloading optimized for NVIDIA GPUs (e.g. RTX 4060 8GB GDDR6, Intel i7-13700HX).
- **Multi-Format Document Ingestion:** Supports PDF (`.pdf`), Markdown (`.md`), Plain Text (`.txt`), and Word Documents (`.docx`).
- **Interactive Gradio Web UI:** Document management library, real-time chat interface, and transparent Agent Reasoning & Citation inspectors.
- **FastAPI REST API:** Full programmatic endpoints for document indexing, deletion, and agentic queries.

---

## 🛠️ Architecture Overview

```
User Query
    │
    ▼
┌──────────────────────┐
│     Query Router     │ ──(Direct / Chit-Chat)──► Direct LLM Response
└──────────┬───────────┘
           │ (Document RAG / Multi-Hop)
           ▼
┌──────────────────────────────┐
│ Query Decomposition/Rewriter │
└──────────┬───────────────────┘
           │ Sub-queries
           ▼
┌──────────────────────────────┐
│  Hybrid Vector Store Search  │ ◄─── Document Chunks Index
└──────────┬───────────────────┘
           │ Candidate Chunks
           ▼
┌──────────────────────────────┐
│ Document Grader & Reflection │ ──(Insufficient Context)──► Query Reformulation Loop
└──────────┬───────────────────┘
           │ Graded Context
           ▼
┌──────────────────────────────┐
│ Grounded Generator & Citation│
└──────────┬───────────────────┘
           │
           ▼
Final Answer + Inline Citations + Agent Reasoning Trace
```

---

## 💻 Hardware Requirements

- **Processor:** Modern multi-core CPU (e.g., Intel Core i7 / AMD Ryzen)
- **RAM:** 16 GB DDR4/DDR5 recommended
- **GPU (Recommended):** NVIDIA GPU with 6GB+ VRAM (RTX 4060 8GB offloads all model layers into VRAM)
- **Storage:** ~5 GB free NVMe disk space

---

## 📦 Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Goekdeniz-Guelmez/Local-NotebookLM.git
   cd Local-NotebookLM
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux / macOS:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Ensure the GGUF model is placed in `models/`:**
   ```
   models/Qwen3.8-2B-Q8_0.gguf
   ```

---

## 🖥️ Running the Application

### 1. Launch Interactive Gradio Web UI
```bash
python -m local_notebooklm.web_ui --port 7860
```
Open your browser at `http://localhost:7860`.

### 2. Launch FastAPI REST Server
```bash
uvicorn local_notebooklm.server:app --host 0.0.0.0 --port 8000 --reload
```
API documentation available at `http://localhost:8000/docs`.

### 3. Running with Docker
```bash
# Build Docker image
docker build -t local-agentic-rag .

# Run Gradio UI
docker run -p 7860:7860 local-agentic-rag

# Run FastAPI Server
docker run -e APP_MODE=api -p 8000:8000 local-agentic-rag
```

---

## 📡 REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Hardware and index health status |
| `POST` | `/api/documents/upload` | Upload and index PDF, TXT, MD, DOCX |
| `GET` | `/api/documents` | List all indexed documents |
| `DELETE`| `/api/documents/{doc_id}`| Delete document and remove from vector store |
| `POST` | `/api/query` | Execute Agentic RAG query with reasoning trace |
| `POST` | `/api/chat` | Multi-turn conversational chat turn |
| `POST` | `/api/chat/stream` | **SSE streaming chat** (`event: stage\|token\|citation\|done`, `data: {json}`) |
| `POST` | `/api/vector_store/clear`| Clear all indexed documents |

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 📄 License

Apache-2.0 License.

---

## Qdrant Vector DB + SSE Streaming

See **[docs/qdrant_and_streaming.md](docs/qdrant_and_streaming.md)**.

- **Qdrant** vector backend (default, server `docker compose up -d qdrant` (`qdrant_mode="server"`, default) or embedded/offline `data/qdrant/`), hybrid dense + BM25 sparse with weighted RRF, local `VectorStore` fallback, `get_vector_store()` factory.
- Migrate: `python scripts/migrate_to_qdrant.py --source-dir data/vector_store` (idempotent).
- **SSE streaming**: `POST /api/chat/stream` (`text/event-stream`, `event: token\|stage\|citation\|done`, `data: {json}`); `AgenticRAGPipeline.stream_run(...)`; Gradio `handle_chat_message` generator with throttled partials.

