"""Local embedding generation engine for dense semantic search."""

from __future__ import annotations

import logging
import math
from collections import Counter
from typing import Any, Optional
import numpy as np

from local_notebooklm.config import config

logger = logging.getLogger("local_notebooklm.embeddings")


class EmbeddingEngine:
    """Local embedding generator with SentenceTransformers and fast fallback."""

    _instance: Optional[EmbeddingEngine] = None

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or config.embedding_model_name
        self._model: Any = None
        self._is_initialized = False

    @classmethod
    def get_instance(cls, model_name: Optional[str] = None) -> EmbeddingEngine:
        """Get or create singleton instance of EmbeddingEngine."""
        if cls._instance is None:
            cls._instance = cls(model_name=model_name)
        return cls._instance

    def _init_model(self) -> None:
        """Initialize embedding model."""
        if self._is_initialized:
            return

        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading SentenceTransformer model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            self._is_initialized = True
            logger.info("SentenceTransformer model successfully initialized.")
        except Exception as exc:
            logger.warning(
                "SentenceTransformer not available or failed (%s). "
                "Using fast offline hashed n-gram dense embeddings as fallback.",
                exc,
            )
            self._model = None
            self._is_initialized = True

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Generate normalized dense embedding vectors for a list of texts."""
        self._init_model()

        if not texts:
            return np.empty((0, config.embedding_dim), dtype=np.float32)

        if self._model is not None:
            embeddings = self._model.encode(
                texts,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return embeddings.astype(np.float32)

        # Fallback: Fast deterministic semantic hash-dense embedding
        return self._fallback_embed(texts)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding vector for a single query."""
        res = self.embed_texts([query])
        return res[0] if len(res) > 0 else np.zeros(config.embedding_dim, dtype=np.float32)

    def _fallback_embed(self, texts: list[str]) -> np.ndarray:
        """Fallback dense vectorizer using deterministic hashed n-grams."""
        dim = config.embedding_dim
        vectors = np.zeros((len(texts), dim), dtype=np.float32)

        for i, text in enumerate(texts):
            tokens = text.lower().split()
            if not tokens:
                continue

            vec = np.zeros(dim, dtype=np.float32)
            for j, token in enumerate(tokens):
                # Hash unigram and bigram
                h1 = hash(token) % dim
                vec[h1] += 1.0 / math.sqrt(j + 1)

                if j > 0:
                    bigram = f"{tokens[j-1]}_{token}"
                    h2 = hash(bigram) % dim
                    vec[h2] += 1.5 / math.sqrt(j + 1)

            norm = np.linalg.norm(vec)
            if norm > 1e-6:
                vec /= norm
            vectors[i] = vec

        return vectors


class BM25Ranker:
    """Lightweight in-memory BM25 ranker for hybrid search scoring."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = 0
        self.avg_doc_len = 0.0
        self.doc_freqs: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.doc_lens: list[int] = []
        self.tokenized_corpus: list[list[str]] = []

    def fit(self, documents: list[str]) -> None:
        """Fit BM25 statistics on the corpus."""
        self.corpus_size = len(documents)
        self.tokenized_corpus = [doc.lower().split() for doc in documents]
        self.doc_lens = [len(doc) for doc in self.tokenized_corpus]
        self.avg_doc_len = (
            sum(self.doc_lens) / self.corpus_size if self.corpus_size > 0 else 0.0
        )

        # Document frequencies
        self.doc_freqs = Counter()
        for doc in self.tokenized_corpus:
            unique_terms = set(doc)
            for term in unique_terms:
                self.doc_freqs[term] += 1

        # Inverse document frequency with smoothing
        self.idf = {}
        for term, freq in self.doc_freqs.items():
            self.idf[term] = math.log(
                (self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0
            )

    def score(self, query: str) -> np.ndarray:
        """Calculate BM25 scores for each document given the query."""
        if self.corpus_size == 0:
            return np.array([])

        q_terms = query.lower().split()
        scores = np.zeros(self.corpus_size, dtype=np.float32)

        for term in q_terms:
            if term not in self.idf:
                continue
            idf_val = self.idf[term]

            for i, doc in enumerate(self.tokenized_corpus):
                term_count = doc.count(term)
                if term_count == 0:
                    continue

                doc_len = self.doc_lens[i]
                numerator = term_count * (self.k1 + 1)
                denominator = term_count + self.k1 * (
                    1 - self.b + self.b * (doc_len / (self.avg_doc_len + 1e-6))
                )
                scores[i] += idf_val * (numerator / denominator)

        # Normalize scores to [0, 1] range if max score > 0
        max_s = np.max(scores) if len(scores) > 0 else 0.0
        if max_s > 0:
            scores /= max_s

        return scores
