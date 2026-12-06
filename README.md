# Local-NotebookLM: Agentic Document RAG

**100% offline Agentic Retrieval-Augmented Generation** on local hardware. A local **GGUF LLM**
runs on your machine via `llama.cpp` with optional **CUDA** offload — no external APIs, no
telemetry, and your documents never leave your computer. On top sits **Qdrant** hybrid search (dense + BM25, RRF), multi-step retrieval, self-grading, rewriting, grounded **citations**, **SSE streaming**, a **Gradio** UI and a **FastAPI** API.

**No model is hardcoded.** `model_path`, `n_gpu_layers`, `n_ctx`, `n_threads`, `temperature`, `max_tokens`, `vector_backend`, `qdrant_*`, `embedding_*`, `chunk_*`, `top_k` are configuration — swap any `.gguf` or change backends without touching code.

## Architecture

```mermaid
flowchart TD
    U[User query] --> R{Query Router}
    R -->|Direct / chit-chat| A[Local LLM answer]
    R -->|Document RAG| H[Hybrid search<br/>Qdrant dense + BM25 sparse, RRF]
    H --> G[Grade documents]
    G -->|relevant| S[Grounded synthesis + citations]
    G -->|not relevant| W[Rewrite query] --> H
    S --> O[Answer + citations + reasoning trace]
    A --> O
```

## Streaming (SSE)

`POST /api/chat/stream` → `text/event-stream`; `AgenticRAGPipeline.stream_run(...)`; Gradio generator.

```mermaid
sequenceDiagram
    participant Client
    participant API
    participant Agent
    Client->>API: POST /api/chat/stream {query,...}
    Agent-->>Client: event: stage  (data: {json})
    Agent-->>Client: event: token  (answer tokens)
    Agent-->>Client: event: citation
    Agent-->>Client: event: done   (AgenticRAGResponse)
```

Ordered `stage → token → done`; `data: {json}\n\n`; throttled; `/api/query` & `/api/chat` unchanged.

## Qdrant vector backend

- `vector_backend="qdrant"` (default); hybrid **dense (384-dim MiniLM, cosine) + sparse BM25 + weighted RRF**; local `VectorStore` fallback.
- `qdrant_mode="server"` (default, `http://localhost:6333`) or `"embedded"` (`data/qdrant/`, offline); `qdrant_collection="notebooklm_chunks"`.
- Run server: `docker compose up -d qdrant`. Migrate legacy store: `python scripts/migrate_to_qdrant.py --source-dir data/vector_store` (idempotent).
- Factory `get_vector_store()`. Details: [docs/qdrant_and_streaming.md](docs/qdrant_and_streaming.md).

## Install

```bash
git clone https://github.com/Goekdeniz-Guelmez/Local-NotebookLM.git && cd Local-NotebookLM
python -m venv venv && venv\Scripts\activate      # Windows; source venv/bin/activate on Linux/macOS
pip install -r requirements.txt                   # place any local GGUF in models/
docker compose up -d qdrant                       # optional Qdrant server (or use embedded)
```

## Run

```bash
python -m local_notebooklm.web_ui --port 7860                    # Gradio -> http://localhost:7860
uvicorn local_notebooklm.server:app --host 0.0.0.0 --port 8000   # FastAPI -> /docs
```

## Change the model (nothing hardcoded)

1. Copy your `.gguf` into `models/`; point `model_path` at it in `local_notebooklm/config.py`
   (`model_path: Path = Path("models/my-model.gguf")`); restart.
2. Tune `n_gpu_layers`, `n_ctx`, `n_threads`, `temperature`, `max_tokens`.
3. `LocalLLM.format_prompt` uses **ChatML** (`<|im_start|>…<|im_end|>`); adjust it if your model
   uses another chat template. Embeddings are independent (`embedding_model_name`).

## API

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Hardware + index health |
| `POST` | `/api/documents/upload` | Upload + index PDF/TXT/MD/DOCX |
| `GET` | `/api/documents` | List indexed documents |
| `DELETE` | `/api/documents/{doc_id}` | Delete document + chunks |
| `POST` | `/api/query` | Agentic RAG query + reasoning trace |
| `POST` | `/api/chat` | Multi-turn chat |
| `POST` | `/api/chat/stream` | **SSE streaming** `stage\|token\|citation\|done` |
| `POST` | `/api/vector_store/clear` | Clear all indexed documents |

## Features

- Agentic LangGraph router + multi-hop retrieval + document grading + self-correcting rewrite.
- Grounded answers with `[Source: file, Page X]` citations + reasoning trace + CoT.
- Multi-format ingestion (PDF, Markdown, TXT, DOCX); hierarchical chunking.
- SSE token streaming to Gradio + FastAPI; live reasoning; parallel citations.
- 100% offline; optional CUDA (e.g. RTX 4060 8GB); ~16GB RAM; ~5GB disk; model-agnostic.

## Tests

```bash
pytest tests/ -v
```

## License
Apache-2.0. See `docs/` for details.
