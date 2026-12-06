# Qdrant Vector DB + SSE Streaming

## Qdrant vector backend (default)

The vector store is backed by **Qdrant** by default (`vector_backend="qdrant"`), with the
original local JSON + NumPy `VectorStore` kept as an automatic fallback
(`vector_backend="local"`, or used automatically if Qdrant is unavailable).

- **Embedded mode** (`qdrant_mode="embedded"`): local, offline, persists to `data/qdrant/`. No server needed.
- **Server mode** (`qdrant_mode="server"`, default): connects to `qdrant_url` (default `http://localhost:6333`).
  Start one with `docker compose up -d qdrant` (see `docker-compose.yml`); local `VectorStore` fallback applies if unreachable.

Config fields (`local_notebooklm/config.py`):

| field | default | meaning |
| :--- | :--- | :--- |
| `vector_backend` | `"qdrant"` | `"qdrant"` or `"local"` |
| `qdrant_mode` | `"server"` | `"embedded"` or `"server"` |
| `qdrant_path` | `data/qdrant` | embedded storage dir |
| `qdrant_url` | `http://localhost:6333` | server URL |
| `qdrant_collection` | `notebooklm_chunks` | collection name |

### `QdrantVectorStore` (`local_notebooklm/qdrant_store.py`)

Same public interface as `VectorStore`:

- `add_chunks(chunks, embeddings=None, batch_size=64)`
- `search(query, top_k, min_score, doc_id_filter, dense_weight, sparse_weight)`
- `delete_document(doc_id)`, `clear()`, `list_documents()`, `chunks`, `get_instance()`

- Collection: named dense `VectorParams(size=384, distance=COSINE)` + named sparse field
  (`SparseVectorParams(modifier=Modifier.IDF)`) for BM25 term weights.
- Payload per point: `chunk_id`, `doc_id`, `filename`, `page_number`, `section_title`, `text`, `metadata`.
- Point ID: deterministic **UUID5** of `chunk_id` (idempotent upsert); batched upserts.
- **Hybrid search**: `Prefetch` dense + `Prefetch` sparse -> `RrfQuery` weighted fusion
  (`dense_weight` / `sparse_weight`); mapped back to `SearchResult`
  (`dense_score`, `sparse_score`, `combined_score`).
- `BM25Ranker` kept only as fallback when sparse vectors are disabled (`enable_sparse=False`).

### Factory

`get_vector_store()` (`local_notebooklm/vector_store.py`) returns Qdrant or local based on
`config.vector_backend`, with local fallback on any Qdrant error. Used in `agent.py`,
`server.py`, `web_ui.py`. `VectorStore` remains importable as a safety fallback.

### Migration / backfill

```bash
python scripts/migrate_to_qdrant.py \
    --source-dir data/vector_store \
    --qdrant-mode embedded --qdrant-path data/qdrant \
    --collection notebooklm_chunks
```

Reads legacy `chunks_metadata.json` + `embeddings.npy`, re-embeds if missing/mismatched
(or `--re-embed`), upserts in batches. **Idempotent** (UUID5 IDs) — safe to re-run.

### Docker

```bash
docker compose up -d qdrant   # named volume `qdrant_storage`
```
Set `qdrant_mode="server"`, `qdrant_url="http://localhost:6333"`.

---

## SSE streaming to Gradio

### B1. Agent `stream_run` (`local_notebooklm/agent.py`)

```python
def stream_run(query, chat_history=None, doc_id_filter=None, stream_tokens=True) -> Generator[dict]
```

Uses `self.graph.stream(initial_state, stream_mode="updates")`; emits **ordered**
`stage -> token -> done` events:

- `{"type": "stage", "stage": ..., "node": ..., "details": ..., "thought": ...}`
- `{"type": "token", "content": ...}` — answer tokens as produced
- `{"type": "citation", ...}` — source citations
- `{"type": "done", "response": AgenticRAGResponse}` (terminal)
- `{"type": "error", "message": ...}` on failure

Reuses `llm.stream_generate()` inside `generate_answer` when streaming; the synthesis stage
(`4. Grounded Synthesis & Citations`) is emitted before answer tokens. Relevance grading is a
proper graph node (`grade_documents`) + conditional routing (`route_after_grade`), and
`doc_id_filter` is applied to retrieval. The blocking `run()` API is unchanged.

### B2. FastAPI SSE `POST /api/chat/stream` (`local_notebooklm/server.py`)

Returns `StreamingResponse(..., media_type="text/event-stream")`. Each SSE message:

```
event: token|stage|citation|done
data: {json}

```

(`data: {json}\n\n`; `Cache-Control: no-cache`, `X-Accel-Buffering: no`.) `/api/query` and
`/api/chat` are unchanged for backward compatibility. Reconnectable (no server-side session).

### B3. Gradio streaming (`local_notebooklm/web_ui.py`)

`handle_chat_message(...)` is a **generator** bound directly to Gradio events (Gradio streams
over its own SSE; no manual JS parsing needed). It yields incremental
`(chatbot_partial, citations_partial, reasoning_partial)`:

- live reasoning trace filling in per stage
- answer tokens appended incrementally
- citations panel updating in parallel
- throttled ~50ms / N-token batching (`STREAM_THROTTLE_SECONDS`, `STREAM_TOKEN_BATCH`)
- final single emit; **no duplicate final message**

An optional custom-SSE JS client can read `text/event-stream` from `POST /api/chat/stream`
for a fully custom experience; Gradio's native generator streaming needs no JS.

---

## Tests

```bash
pytest tests/test_qdrant_store.py tests/test_streaming.py tests/test_vector_store.py -v
```

- Qdrant: upsert/search/delete/clear, payload round-trip, doc filter, UUID5, idempotency,
  sparse-on/off, `min_score`/`top_k`, `dense_weight`/`sparse_weight`.
- Integration: legacy -> Qdrant migration + query parity; re-embed.
- SSE: ordered `stage -> token -> done`, citation, `done` payload, event framing,
  `/api/chat/stream` + reconnect, non-streaming endpoints intact.
- Gradio: generator yields monotonic partials; no duplicate final message.
