"""Persistent local vector database with hybrid search and atomic storage."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Any, Optional
import numpy as np
from pydantic import BaseModel, Field

from local_notebooklm.config import config
from local_notebooklm.embeddings import BM25Ranker, EmbeddingEngine

logger = logging.getLogger("local_notebooklm.vector_store")


class DocumentChunk(BaseModel):
    """Metadata and content for a single document chunk."""

    chunk_id: str = Field(description="Unique identifier for the chunk.")
    doc_id: str = Field(description="Identifier of the parent document.")
    filename: str = Field(description="Original document filename.")
    page_number: Optional[int] = Field(
        default=None, description="Page number where chunk originates."
    )
    section_title: Optional[str] = Field(
        default=None, description="Heading or section title if identified."
    )
    text: str = Field(description="Textual content of the chunk.")
    score: float = Field(
        default=0.0, description="Relevance score assigned during search."
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional custom metadata."
    )


class SearchResult(BaseModel):
    """Result item returned by vector store retrieval."""

    chunk: DocumentChunk
    dense_score: float = 0.0
    sparse_score: float = 0.0
    combined_score: float = 0.0


class VectorStore:
    """Persistent local vector store using dense embeddings and BM25 hybrid search."""

    _instance: Optional[VectorStore] = None

    def __init__(self, storage_dir: Optional[Path] = None) -> None:
        self.storage_dir = storage_dir or config.vector_db_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.storage_dir / "chunks_metadata.json"
        self.vectors_file = self.storage_dir / "embeddings.npy"

        self.chunks: list[DocumentChunk] = []
        self.embeddings: np.ndarray = np.empty((0, config.embedding_dim), dtype=np.float32)
        self.bm25 = BM25Ranker()
        self.embedding_engine = EmbeddingEngine.get_instance()

        self._load()

    @classmethod
    def get_instance(cls, storage_dir: Optional[Path] = None) -> VectorStore:
        """Get or initialize singleton instance of VectorStore."""
        if cls._instance is None:
            cls._instance = cls(storage_dir=storage_dir)
        return cls._instance

    def _load(self) -> None:
        """Load stored chunks metadata and dense vectors from disk."""
        if self.metadata_file.exists() and self.vectors_file.exists():
            try:
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    raw_chunks = json.load(f)
                self.chunks = [DocumentChunk(**item) for item in raw_chunks]
                self.embeddings = np.load(self.vectors_file).astype(np.float32)

                # Rebuild BM25 index on loaded corpus
                if self.chunks:
                    texts = [chunk.text for chunk in self.chunks]
                    self.bm25.fit(texts)

                logger.info(
                    "Loaded %d chunks and embeddings from %s",
                    len(self.chunks),
                    self.storage_dir,
                )
            except Exception as exc:
                logger.error("Failed to load vector store from disk: %s", exc)
                self.chunks = []
                self.embeddings = np.empty((0, config.embedding_dim), dtype=np.float32)

    def _save_atomic(self) -> None:
        """Atomically persist chunks metadata and vector embeddings."""
        try:
            # 1. Atomic write of JSON metadata
            temp_meta = tempfile.NamedTemporaryFile(
                "w",
                dir=str(self.storage_dir),
                delete=False,
                encoding="utf-8",
                suffix=".tmp",
            )
            try:
                data = [chunk.model_dump() for chunk in self.chunks]
                json.dump(data, temp_meta, indent=2, ensure_ascii=False)
                temp_meta.flush()
            finally:
                temp_meta.close()

            # Atomic replace
            Path(temp_meta.name).replace(self.metadata_file)

            # 2. Atomic write of numpy vectors
            temp_vec = tempfile.NamedTemporaryFile(
                "wb",
                dir=str(self.storage_dir),
                delete=False,
                suffix=".tmp.npy",
            )
            temp_vec_path = Path(temp_vec.name)
            temp_vec.close()

            np.save(temp_vec_path, self.embeddings)
            temp_vec_path.replace(self.vectors_file)

            logger.info("Successfully persisted %d chunks to disk.", len(self.chunks))
        except Exception as exc:
            logger.error("Error persisting vector store: %s", exc)
            raise

    def add_chunks(self, new_chunks: list[DocumentChunk]) -> None:
        """Add new chunks, generate embeddings, update BM25, and persist."""
        if not new_chunks:
            return

        texts = [chunk.text for chunk in new_chunks]
        new_embeddings = self.embedding_engine.embed_texts(texts)

        if len(self.chunks) == 0:
            self.embeddings = new_embeddings
            self.chunks = list(new_chunks)
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])
            self.chunks.extend(new_chunks)

        # Fit BM25 on all chunks
        all_texts = [chunk.text for chunk in self.chunks]
        self.bm25.fit(all_texts)

        self._save_atomic()

    def delete_document(self, doc_id: str) -> int:
        """Remove all chunks associated with a document ID."""
        keep_indices = [
            i for i, chunk in enumerate(self.chunks) if chunk.doc_id != doc_id
        ]
        deleted_count = len(self.chunks) - len(keep_indices)

        if deleted_count > 0:
            self.chunks = [self.chunks[i] for i in keep_indices]
            if len(keep_indices) > 0:
                self.embeddings = self.embeddings[keep_indices]
                self.bm25.fit([chunk.text for chunk in self.chunks])
            else:
                self.embeddings = np.empty((0, config.embedding_dim), dtype=np.float32)
                self.bm25 = BM25Ranker()

            self._save_atomic()
            logger.info(
                "Deleted document %s (%d chunks removed).", doc_id, deleted_count
            )

        return deleted_count

    def clear(self) -> None:
        """Clear all stored documents and vectors."""
        self.chunks = []
        self.embeddings = np.empty((0, config.embedding_dim), dtype=np.float32)
        self.bm25 = BM25Ranker()
        self._save_atomic()

    def list_documents(self) -> list[dict[str, Any]]:
        """List distinct indexed documents with chunk count and metadata."""
        docs_map: dict[str, dict[str, Any]] = {}
        for chunk in self.chunks:
            if chunk.doc_id not in docs_map:
                docs_map[chunk.doc_id] = {
                    "doc_id": chunk.doc_id,
                    "filename": chunk.filename,
                    "total_chunks": 0,
                    "pages": set(),
                }
            docs_map[chunk.doc_id]["total_chunks"] += 1
            if chunk.page_number is not None:
                docs_map[chunk.doc_id]["pages"].add(chunk.page_number)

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

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        doc_id_filter: Optional[str] = None,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
    ) -> list[SearchResult]:
        """Perform hybrid search over indexed document chunks."""
        if not self.chunks or len(self.chunks) == 0:
            return []

        k = top_k if top_k is not None else config.top_k
        min_threshold = min_score if min_score is not None else 0.0

        # 1. Dense cosine similarity
        query_vec = self.embedding_engine.embed_query(query)
        if len(self.embeddings) > 0 and query_vec.shape[0] == self.embeddings.shape[1]:
            # Dot product for L2-normalized embeddings is cosine similarity
            dense_scores = np.dot(self.embeddings, query_vec)
            # Clip negative values
            dense_scores = np.maximum(dense_scores, 0.0)
        else:
            dense_scores = np.zeros(len(self.chunks), dtype=np.float32)

        # 2. Sparse BM25 similarity
        sparse_scores = self.bm25.score(query)
        if len(sparse_scores) != len(self.chunks):
            sparse_scores = np.zeros(len(self.chunks), dtype=np.float32)

        # 3. Hybrid scoring combination
        combined_scores = (
            dense_weight * dense_scores + sparse_weight * sparse_scores
        )

        results: list[SearchResult] = []
        for i, chunk in enumerate(self.chunks):
            # Apply optional doc_id filter
            if doc_id_filter and chunk.doc_id != doc_id_filter:
                continue

            score = float(combined_scores[i])
            if score >= min_threshold:
                chunk_copy = chunk.model_copy(deep=True)
                chunk_copy.score = score
                results.append(
                    SearchResult(
                        chunk=chunk_copy,
                        dense_score=float(dense_scores[i]),
                        sparse_score=float(sparse_scores[i]),
                        combined_score=score,
                    )
                )

        # Sort descending by combined score
        results.sort(key=lambda r: r.combined_score, reverse=True)
        return results[:k]


def get_vector_store() -> Any:
    """Factory returning the configured vector store backend.

    Returns a :class:`QdrantVectorStore` when ``config.vector_backend == "qdrant"``,
    otherwise the local :class:`VectorStore`. If Qdrant is unavailable for any
    reason, falls back to the local store so nothing breaks.
    """
    backend = (config.vector_backend or "local").lower()
    if backend == "qdrant":
        try:
            from local_notebooklm.qdrant_store import QdrantVectorStore

            return QdrantVectorStore.get_instance()
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.warning(
                "Qdrant backend unavailable (%s); falling back to local VectorStore.",
                exc,
            )
            return VectorStore.get_instance()
    return VectorStore.get_instance()
