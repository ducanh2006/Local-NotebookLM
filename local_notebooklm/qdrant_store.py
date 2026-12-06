"""Qdrant-backed vector store with hybrid dense + sparse (BM25) search.

Implements the same public interface as :class:`local_notebooklm.vector_store.VectorStore`
so callers do not need to change when switching backends.

- Dense vectors: ``all-MiniLM-L6-v2`` (384-dim) cosine similarity.
- Sparse vectors: BM25-style term weights in a named sparse field (Qdrant ``Modifier.IDF``).
- Hybrid search: Qdrant ``Prefetch`` (dense + sparse) + weighted ``RrfQuery`` fusion.
- Deterministic UUID5 point IDs from ``chunk_id`` (idempotent upsert).
- Batched upserts.
- Local :class:`BM25Ranker` kept only as fallback when sparse vectors are disabled.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from local_notebooklm.config import config
from local_notebooklm.embeddings import BM25Ranker, EmbeddingEngine
from local_notebooklm.vector_store import DocumentChunk, SearchResult

logger = logging.getLogger("local_notebooklm.qdrant_store")

# Named vectors inside each Qdrant point.
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

# Hash space size for mapping BM25 terms -> sparse vector indices (u32 range).
SPARSE_SPACE = 1 << 20

# Deterministic UUID5 namespace for point IDs.
UUID_NAMESPACE = uuid.NAMESPACE_DNS

# Payload fields persisted per point.
PAYLOAD_FIELDS = (
    "chunk_id",
    "doc_id",
    "filename",
    "page_number",
    "section_title",
    "text",
    "metadata",
)


def _tokenize(text: str) -> list[str]:
    """Tokenize text the same way :class:`BM25Ranker` does (lowercase split)."""
    return text.lower().split()


def _term_index(term: str) -> int:
    """Map a term to a stable sparse-vector index via hashing."""
    digest = hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") % SPARSE_SPACE


def _sparse_vector_for_text(text: str) -> qmodels.SparseVector:
    """Build a BM25 term-weight sparse vector (term frequencies; Qdrant applies IDF)."""
    counts = Counter(_tokenize(text))
    aggregated: dict[int, float] = {}
    for term, count in counts.items():
        idx = _term_index(term)
        aggregated[idx] = aggregated.get(idx, 0.0) + float(count)
    indices = sorted(aggregated)
    return qmodels.SparseVector(
        indices=indices,
        values=[aggregated[i] for i in indices],
    )


def _query_sparse_vector(query: str) -> qmodels.SparseVector:
    """Build a sparse query vector (1.0 per distinct query term)."""
    indices = sorted({_term_index(term) for term in _tokenize(query)})
    return qmodels.SparseVector(indices=indices, values=[1.0] * len(indices))


def chunk_point_id(chunk_id: str) -> str:
    """Deterministic UUID5 from ``chunk_id`` (idempotent upserts)."""
    return str(uuid.uuid5(UUID_NAMESPACE, chunk_id))


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors."""
    if not a or not b:
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _sparse_dot(query: dict[int, float], doc: dict[int, float]) -> float:
    """Raw sparse dot product (for reporting; Qdrant applies IDF for ranking)."""
    total = 0.0
    for idx, value in query.items():
        total += value * doc.get(idx, 0.0)
    return total


class QdrantVectorStore:
    """Qdrant vector store with hybrid dense + sparse search.

    Same public interface as :class:`local_notebooklm.vector_store.VectorStore`.
    """

    _instance: Optional[QdrantVectorStore] = None

    def __init__(
        self,
        client: Optional[QdrantClient] = None,
        collection_name: Optional[str] = None,
        embedding_engine: Optional[EmbeddingEngine] = None,
        embedding_dim: Optional[int] = None,
        enable_sparse: bool = True,
    ) -> None:
        self.collection_name = collection_name or config.qdrant_collection
        self.embedding_engine = embedding_engine or EmbeddingEngine.get_instance()
        self.embedding_dim = embedding_dim or config.embedding_dim
        self._use_sparse = enable_sparse
        # Fallback ranker used only when sparse vectors are disabled.
        self.bm25 = BM25Ranker()

        self.client = client if client is not None else self._build_client()
        self._ensure_collection()

    # ------------------------------------------------------------------ setup
    @classmethod
    def get_instance(cls) -> QdrantVectorStore:
        """Get or initialize singleton QdrantVectorStore."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _build_client(self) -> QdrantClient:
        """Build an embedded (local dir) or server Qdrant client."""
        mode = (config.qdrant_mode or "embedded").lower()
        if mode == "server":
            logger.info("Connecting to Qdrant server at %s", config.qdrant_url)
            return QdrantClient(url=config.qdrant_url)
        path = Path(config.qdrant_path)
        path.mkdir(parents=True, exist_ok=True)
        logger.info("Using Qdrant embedded mode at %s", path)
        return QdrantClient(path=str(path))

    def _ensure_collection(self) -> None:
        """Create the collection (dense + sparse) and payload indexes if missing."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: qmodels.VectorParams(
                        size=self.embedding_dim,
                        distance=qmodels.Distance.COSINE,
                    )
                },
                sparse_vectors_config=(
                    {
                        SPARSE_VECTOR_NAME: qmodels.SparseVectorParams(
                            modifier=qmodels.Modifier.IDF
                        )
                    }
                    if self._use_sparse
                    else None
                ),
            )
            logger.info(
                "Created Qdrant collection %s (dense=%d, sparse=%s)",
                self.collection_name,
                self.embedding_dim,
                self._use_sparse,
            )
        try:
            import warnings

            with warnings.catch_warnings():
                # Local embedded Qdrant ignores payload indexes; harmless on server.
                warnings.simplefilter("ignore")
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="doc_id",
                    field_schema=qmodels.PayloadSchemaType.KEYWORD,
                )
        except Exception:  # index may already exist
            pass

    # --------------------------------------------------------------- mutation
    def add_chunks(
        self,
        new_chunks: list[DocumentChunk],
        embeddings: Optional[np.ndarray] = None,
        batch_size: int = 64,
    ) -> None:
        """Upsert chunks in batches with dense + sparse vectors and payload.

        ``embeddings`` may be supplied (e.g. by the migration script); otherwise
        dense vectors are generated locally. Re-running is idempotent because
        point IDs are deterministic UUID5 of ``chunk_id``.
        """
        if not new_chunks:
            return

        texts = [chunk.text for chunk in new_chunks]
        if embeddings is None:
            dense_vectors = self.embedding_engine.embed_texts(texts)
        else:
            dense_vectors = np.asarray(embeddings, dtype=np.float32)
            if dense_vectors.shape[0] != len(new_chunks):
                raise ValueError(
                    "embeddings row count does not match number of chunks "
                    f"({dense_vectors.shape[0]} != {len(new_chunks)})"
                )
            if dense_vectors.shape[1] != self.embedding_dim:
                raise ValueError(
                    f"embeddings dim {dense_vectors.shape[1]} != {self.embedding_dim}"
                )

        points: list[qmodels.PointStruct] = []
        for chunk, vec in zip(new_chunks, dense_vectors):
            payload = self._chunk_to_payload(chunk)
            vector: dict[str, Any] = {DENSE_VECTOR_NAME: np.asarray(vec, dtype=np.float32).tolist()}
            if self._use_sparse:
                vector[SPARSE_VECTOR_NAME] = _sparse_vector_for_text(chunk.text)
            points.append(
                qmodels.PointStruct(
                    id=chunk_point_id(chunk.chunk_id),
                    vector=vector,
                    payload=payload,
                )
            )

        for start in range(0, len(points), max(1, batch_size)):
            batch = points[start : start + max(1, batch_size)]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
                wait=True,
            )
        logger.info("Upserted %d chunks into Qdrant collection %s", len(points), self.collection_name)

    def delete_document(self, doc_id: str) -> int:
        """Remove all chunks associated with a document ID. Returns count removed."""
        flt = self._doc_filter(doc_id)
        count = self.client.count(
            collection_name=self.collection_name,
            count_filter=flt,
            exact=True,
        ).count
        if count > 0:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=qmodels.FilterSelector(filter=flt),
                wait=True,
            )
            logger.info("Deleted document %s (%d chunks removed).", doc_id, count)
        return int(count)

    def clear(self) -> None:
        """Clear all stored documents and vectors (recreate empty collection)."""
        self.client.delete_collection(self.collection_name)
        self._ensure_collection()
        logger.info("Cleared Qdrant collection %s", self.collection_name)

    # ------------------------------------------------------------------ query
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        doc_id_filter: Optional[str] = None,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
    ) -> list[SearchResult]:
        """Hybrid dense + sparse search with weighted RRF fusion -> SearchResult."""
        k = top_k if top_k is not None else config.top_k
        min_threshold = min_score if min_score is not None else 0.0

        if self._use_sparse:
            return self._hybrid_search(
                query=query,
                k=k,
                min_threshold=min_threshold,
                doc_id_filter=doc_id_filter,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
            )
        return self._dense_bm25_fallback(
            query=query,
            k=k,
            min_threshold=min_threshold,
            doc_id_filter=doc_id_filter,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )

    def _hybrid_search(
        self,
        query: str,
        k: int,
        min_threshold: float,
        doc_id_filter: Optional[str],
        dense_weight: float,
        sparse_weight: float,
    ) -> list[SearchResult]:
        """Qdrant hybrid query: dense + sparse prefetch, weighted RRF fusion."""
        query_vec = self.embedding_engine.embed_query(query)
        query_dense = [float(x) for x in np.asarray(query_vec, dtype=np.float32).tolist()]
        query_sparse = _query_sparse_vector(query)
        sparse_query_terms = {int(i): float(v) for i, v in zip(query_sparse.indices, query_sparse.values)}

        query_filter = self._doc_filter(doc_id_filter)
        oversample = max(k * 4, k + 8, 8)

        prefetch: list[qmodels.Prefetch] = [
            qmodels.Prefetch(
                query=query_dense,
                using=DENSE_VECTOR_NAME,
                limit=oversample,
                filter=query_filter,
            )
        ]
        weights: list[float] = [float(dense_weight)]
        if query_sparse.indices:
            prefetch.append(
                qmodels.Prefetch(
                    query=query_sparse,
                    using=SPARSE_VECTOR_NAME,
                    limit=oversample,
                    filter=query_filter,
                )
            )
            weights.append(float(sparse_weight))

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch,
            query=qmodels.RrfQuery(rrf=qmodels.Rrf(weights=weights)),
            query_filter=query_filter,
            limit=oversample,
            with_payload=True,
            with_vectors=True,
        )

        results: list[SearchResult] = []
        for point in response.points:
            payload = point.payload or {}
            chunk = self._payload_to_chunk(payload)
            dense_score = _cosine(query_dense, self._point_dense(point))
            sparse_score = _sparse_dot(sparse_query_terms, self._point_sparse(point))
            combined = float(point.score)
            if combined < min_threshold:
                continue
            chunk.score = combined
            results.append(
                SearchResult(
                    chunk=chunk,
                    dense_score=dense_score,
                    sparse_score=sparse_score,
                    combined_score=combined,
                )
            )

        results.sort(key=lambda r: r.combined_score, reverse=True)
        return results[:k]

    def _dense_bm25_fallback(
        self,
        query: str,
        k: int,
        min_threshold: float,
        doc_id_filter: Optional[str],
        dense_weight: float,
        sparse_weight: float,
    ) -> list[SearchResult]:
        """Fallback hybrid: dense from Qdrant + local BM25Ranker (no sparse vectors)."""
        points = self._scroll_all(with_vectors=True, doc_id_filter=doc_id_filter)
        if not points:
            return []

        texts = [str((p.payload or {}).get("text", "")) for p in points]
        self.bm25.fit(texts)
        sparse_scores = self.bm25.score(query)
        if len(sparse_scores) != len(points):
            sparse_scores = np.zeros(len(points), dtype=np.float32)

        query_vec = np.asarray(self.embedding_engine.embed_query(query), dtype=np.float32)

        results: list[SearchResult] = []
        for i, point in enumerate(points):
            payload = point.payload or {}
            chunk = self._payload_to_chunk(payload)
            dense_vec = self._point_dense(point)
            dense_score = _cosine(query_vec.tolist(), dense_vec)
            # clip negative dense like local store
            dense_score = max(dense_score, 0.0)
            sparse = float(sparse_scores[i])
            combined = float(dense_weight) * dense_score + float(sparse_weight) * sparse
            if combined < min_threshold:
                continue
            chunk.score = combined
            results.append(
                SearchResult(
                    chunk=chunk,
                    dense_score=dense_score,
                    sparse_score=sparse,
                    combined_score=combined,
                )
            )

        results.sort(key=lambda r: r.combined_score, reverse=True)
        return results[:k]

    # ------------------------------------------------------------------ reads
    @property
    def chunks(self) -> list[DocumentChunk]:
        """All chunks currently stored (scrolls the collection)."""
        return [self._payload_to_chunk(p.payload or {}) for p in self._scroll_all()]

    def list_documents(self) -> list[dict[str, Any]]:
        """List distinct indexed documents with chunk count and page count."""
        docs_map: dict[str, dict[str, Any]] = {}
        for point in self._scroll_all():
            payload = point.payload or {}
            doc_id = str(payload.get("doc_id", ""))
            if doc_id not in docs_map:
                docs_map[doc_id] = {
                    "doc_id": doc_id,
                    "filename": payload.get("filename", ""),
                    "total_chunks": 0,
                    "pages": set(),
                }
            docs_map[doc_id]["total_chunks"] += 1
            page = payload.get("page_number")
            if page is not None:
                docs_map[doc_id]["pages"].add(page)

        result: list[dict[str, Any]] = []
        for info in docs_map.values():
            result.append(
                {
                    "doc_id": info["doc_id"],
                    "filename": info["filename"],
                    "total_chunks": info["total_chunks"],
                    "page_count": len(info["pages"]) if info["pages"] else 1,
                }
            )
        return result

    def _scroll_all(
        self,
        with_vectors: bool = False,
        doc_id_filter: Optional[str] = None,
        batch: int = 256,
    ) -> list[Any]:
        """Scroll through every point in the collection."""
        points: list[Any] = []
        offset: Optional[Any] = None
        scroll_filter = self._doc_filter(doc_id_filter)
        while True:
            batch_points, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scroll_filter,
                limit=batch,
                offset=offset,
                with_payload=True,
                with_vectors=with_vectors,
            )
            points.extend(batch_points)
            if offset is None:
                break
        return points

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _doc_filter(doc_id: Optional[str]) -> Optional[qmodels.Filter]:
        if not doc_id:
            return None
        return qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="doc_id",
                    match=qmodels.MatchValue(value=doc_id),
                )
            ]
        )

    @staticmethod
    def _chunk_to_payload(chunk: DocumentChunk) -> dict[str, Any]:
        """Serialize a DocumentChunk to the Qdrant payload schema."""
        return {
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "filename": chunk.filename,
            "page_number": chunk.page_number,
            "section_title": chunk.section_title,
            "text": chunk.text,
            "metadata": chunk.metadata or {},
        }

    @staticmethod
    def _payload_to_chunk(payload: dict[str, Any]) -> DocumentChunk:
        """Rebuild a DocumentChunk from a Qdrant payload."""
        return DocumentChunk(
            chunk_id=str(payload.get("chunk_id", "")),
            doc_id=str(payload.get("doc_id", "")),
            filename=str(payload.get("filename", "")),
            page_number=payload.get("page_number"),
            section_title=payload.get("section_title"),
            text=str(payload.get("text", "")),
            metadata=payload.get("metadata") or {},
        )

    @staticmethod
    def _point_dense(point: Any) -> list[float]:
        """Extract dense vector from a point (named vectors)."""
        vector = getattr(point, "vector", None)
        if isinstance(vector, dict):
            dense = vector.get(DENSE_VECTOR_NAME)
        else:
            dense = vector
        if dense is None:
            return []
        return [float(x) for x in dense]

    @staticmethod
    def _point_sparse(point: Any) -> dict[int, float]:
        """Extract sparse vector from a point as {index: value}."""
        vector = getattr(point, "vector", None)
        if not isinstance(vector, dict):
            return {}
        sparse = vector.get(SPARSE_VECTOR_NAME)
        if sparse is None:
            return {}
        indices = getattr(sparse, "indices", None) or []
        values = getattr(sparse, "values", None) or []
        return {int(i): float(v) for i, v in zip(indices, values)}
