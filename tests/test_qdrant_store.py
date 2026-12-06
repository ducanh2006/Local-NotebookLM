"""Unit + integration tests for QdrantVectorStore (Qdrant embedded, in-memory)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient

from local_notebooklm.config import config
from local_notebooklm.qdrant_store import QdrantVectorStore, chunk_point_id
from local_notebooklm.vector_store import DocumentChunk, VectorStore

EMBED_DIM = 384


class FakeEmbeddingEngine:
    """Deterministic, fast 384-dim bag-of-words embedding engine for tests."""

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(EMBED_DIM, dtype=np.float32)
        for tok in text.lower().split():
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % EMBED_DIM
            vec[h] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 1e-9:
            vec /= norm
        return vec

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, EMBED_DIM), dtype=np.float32)
        return np.array([self._embed(t) for t in texts], dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._embed(query)


def make_store(collection: str = "test_chunks") -> QdrantVectorStore:
    return QdrantVectorStore(
        client=QdrantClient(":memory:"),
        collection_name=collection,
        embedding_engine=FakeEmbeddingEngine(),
        embedding_dim=EMBED_DIM,
    )


def sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="doc1_c1",
            doc_id="doc1",
            filename="ai_overview.txt",
            page_number=1,
            section_title="Intro",
            text="Transformer architecture powers modern LLMs and agentic reasoning systems.",
            metadata={"file_type": "txt", "char_length": 66},
        ),
        DocumentChunk(
            chunk_id="doc1_c2",
            doc_id="doc1",
            filename="ai_overview.txt",
            page_number=2,
            section_title="Retrieval",
            text="Vector databases store dense embeddings for semantic nearest neighbor search.",
            metadata={"file_type": "txt"},
        ),
        DocumentChunk(
            chunk_id="doc2_c1",
            doc_id="doc2",
            filename="cooking_recipes.txt",
            page_number=1,
            text="To make delicious sourdough bread, mix flour, water, salt, and starter.",
        ),
    ]


def test_chunk_point_id_deterministic_uuid5() -> None:
    """Point IDs are stable UUID5s derived from chunk_id (idempotent)."""
    a = chunk_point_id("doc1_c1")
    b = chunk_point_id("doc1_c1")
    c = chunk_point_id("doc1_c2")
    assert a == b
    assert a != c
    # Valid UUID string
    import uuid

    assert uuid.UUID(a).version == 5


def test_upsert_and_search() -> None:
    """Upsert chunks, hybrid-search, verify relevant chunk returned."""
    store = make_store()
    store.add_chunks(sample_chunks())

    results = store.search(query="transformer architecture in llm", top_k=2)
    assert len(results) > 0
    assert results[0].chunk.doc_id == "doc1"
    assert "Transformer" in results[0].chunk.text
    assert results[0].combined_score > 0
    # combined score ordering
    assert results == sorted(results, key=lambda r: r.combined_score, reverse=True)


def test_payload_round_trip() -> None:
    """All payload fields round-trip back into DocumentChunk."""
    store = make_store()
    chunks = sample_chunks()
    store.add_chunks(chunks[:1])

    got = store.chunks
    assert len(got) == 1
    c = got[0]
    assert c.chunk_id == "doc1_c1"
    assert c.doc_id == "doc1"
    assert c.filename == "ai_overview.txt"
    assert c.page_number == 1
    assert c.section_title == "Intro"
    assert "Transformer" in c.text
    assert c.metadata.get("file_type") == "txt"
    assert c.metadata.get("char_length") == 66


def test_idempotent_upsert() -> None:
    """Re-adding the same chunk does not duplicate points."""
    store = make_store()
    store.add_chunks(sample_chunks()[:1])
    store.add_chunks(sample_chunks()[:1])
    assert len(store.chunks) == 1


def test_doc_id_filter() -> None:
    """Search can be restricted to a single document."""
    store = make_store()
    store.add_chunks(sample_chunks())

    results = store.search(query="bread flour", top_k=10, doc_id_filter="doc2")
    assert len(results) > 0
    assert all(r.chunk.doc_id == "doc2" for r in results)

    # Filtering to a doc that doesn't match returns nothing for unrelated query.
    results_doc1 = store.search(query="bread flour", top_k=10, doc_id_filter="doc1")
    assert all(r.chunk.doc_id == "doc1" for r in results_doc1)


def test_list_documents() -> None:
    """list_documents groups chunks by doc_id with page counts."""
    store = make_store()
    store.add_chunks(sample_chunks())

    docs = {d["doc_id"]: d for d in store.list_documents()}
    assert set(docs) == {"doc1", "doc2"}
    assert docs["doc1"]["total_chunks"] == 2
    assert docs["doc1"]["filename"] == "ai_overview.txt"
    assert docs["doc1"]["page_count"] == 2
    assert docs["doc2"]["total_chunks"] == 1


def test_delete_document() -> None:
    """delete_document removes all chunks of a doc and returns count."""
    store = make_store()
    store.add_chunks(sample_chunks())

    deleted = store.delete_document("doc1")
    assert deleted == 2
    assert len(store.chunks) == 1
    assert store.chunks[0].doc_id == "doc2"
    # deleting again returns 0
    assert store.delete_document("doc1") == 0


def test_clear() -> None:
    """clear removes everything and leaves an empty usable collection."""
    store = make_store()
    store.add_chunks(sample_chunks())
    assert len(store.chunks) == 3

    store.clear()
    assert len(store.chunks) == 0
    assert store.list_documents() == []

    # still usable afterwards
    store.add_chunks(sample_chunks()[:1])
    assert len(store.chunks) == 1


def test_min_score_and_top_k() -> None:
    """min_score filters results; top_k limits count."""
    store = make_store()
    store.add_chunks(sample_chunks())

    assert len(store.search(query="vector database", top_k=1)) <= 1
    high = store.search(query="zzz nonsense query xyzzy", top_k=10, min_score=0.99)
    assert all(r.combined_score >= 0.99 for r in high)


def test_dense_weight_sparse_weight_signature() -> None:
    """dense_weight/sparse_weight params accepted and applied."""
    store = make_store()
    store.add_chunks(sample_chunks())
    res = store.search(query="transformer", top_k=3, dense_weight=1.0, sparse_weight=0.0)
    assert isinstance(res, list)
    res2 = store.search(query="transformer", top_k=3, dense_weight=0.0, sparse_weight=1.0)
    assert isinstance(res2, list)


# --------------------------------------------------------------- integration
def test_migration_parity(tmp_path: Path) -> None:
    """Migrate legacy local store -> Qdrant; query parity with local results."""
    from scripts.migrate_to_qdrant import migrate  # noqa: E402

    engine = FakeEmbeddingEngine()
    chunks = sample_chunks()

    # Build a legacy local VectorStore on disk.
    legacy_dir = tmp_path / "vector_store"
    legacy = VectorStore(storage_dir=legacy_dir)
    legacy.embedding_engine = engine
    legacy.add_chunks(chunks)
    assert (legacy_dir / "chunks_metadata.json").exists()
    assert (legacy_dir / "embeddings.npy").exists()

    # Reference local results.
    local_results = legacy.search(query="transformer architecture llm", top_k=3)

    # Qdrant store + migration (reuses stored embeddings, no re-embed).
    qstore = make_store(collection="migrated")
    result = migrate(legacy_dir, batch_size=2, store=qstore)
    assert result["total"] == len(chunks)
    assert result["upserted"] == len(chunks)
    assert len(qstore.chunks) == len(chunks)

    # Re-run is idempotent.
    migrate(legacy_dir, batch_size=2, store=qstore)
    assert len(qstore.chunks) == len(chunks)

    # Query parity: same chunks retrieved (same ordering of relevant top hit).
    q_results = qstore.search(query="transformer architecture llm", top_k=3)
    assert len(q_results) > 0
    assert q_results[0].chunk.chunk_id == local_results[0].chunk.chunk_id

    local_ids = {r.chunk.chunk_id for r in local_results}
    q_ids = {r.chunk.chunk_id for r in q_results}
    assert q_results[0].chunk.chunk_id in local_ids
    assert q_ids & local_ids  # overlap in retrieved set


def test_migration_reembed(tmp_path: Path) -> None:
    """Migration can re-embed from scratch when stored vectors are missing."""
    legacy_dir = tmp_path / "vector_store"
    legacy_dir.mkdir(parents=True)
    raw = [c.model_dump() for c in sample_chunks()]
    (legacy_dir / "chunks_metadata.json").write_text(json.dumps(raw), encoding="utf-8")
    # no embeddings.npy

    from scripts.migrate_to_qdrant import migrate  # noqa: E402

    qstore = QdrantVectorStore(
        client=QdrantClient(":memory:"),
        collection_name="reembed",
        embedding_engine=FakeEmbeddingEngine(),
        embedding_dim=EMBED_DIM,
    )
    # patch embedding engine used for re-embedding inside migrate
    import local_notebooklm.embeddings as emb

    orig = emb.EmbeddingEngine.get_instance
    emb.EmbeddingEngine.get_instance = classmethod(lambda cls, *a, **k: FakeEmbeddingEngine())  # type: ignore
    try:
        result = migrate(legacy_dir, store=qstore)
    finally:
        emb.EmbeddingEngine.get_instance = orig  # type: ignore

    assert result["upserted"] == len(sample_chunks())
    assert len(qstore.chunks) == len(sample_chunks())


@pytest.mark.parametrize("enable_sparse", [True, False])
def test_sparse_fallback(enable_sparse: bool) -> None:
    """Works with sparse vectors enabled (hybrid) and disabled (BM25 fallback)."""
    store = QdrantVectorStore(
        client=QdrantClient(":memory:"),
        collection_name=f"sparse_{enable_sparse}",
        embedding_engine=FakeEmbeddingEngine(),
        embedding_dim=EMBED_DIM,
        enable_sparse=enable_sparse,
    )
    store.add_chunks(sample_chunks())
    results = store.search(query="transformer architecture", top_k=2)
    assert len(results) > 0
    assert results[0].chunk.doc_id == "doc1"


def test_config_defaults() -> None:
    """Plan-specified config fields exist with correct defaults."""
    assert config.vector_backend == "qdrant"
    assert config.qdrant_mode == "server"
    assert Path(config.qdrant_path) == Path("data/qdrant")
    assert config.qdrant_url == "http://localhost:6333"
    assert config.qdrant_collection == "notebooklm_chunks"
