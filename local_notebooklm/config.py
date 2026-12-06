"""Configuration settings for Local Agentic RAG system."""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field


class SystemConfig(BaseModel):
    """System and hardware-aware configuration settings."""

    # Model and hardware execution parameters
    model_path: Path = Field(
        default=Path("models/Qwen3.8-2B-Q8_0.gguf"),
        description="Path to local GGUF model.",
    )
    n_gpu_layers: int = Field(
        default=-1,
        description="Number of layers to offload to GPU (-1 for all layers on RTX 4060).",
    )
    n_ctx: int = Field(
        default=4096,
        description="Context window size in tokens.",
    )
    n_threads: int = Field(
        default=8,
        description="Number of CPU worker threads for inference.",
    )
    temperature: float = Field(
        default=0.2,
        description="Sampling temperature for deterministic RAG generation.",
    )
    max_tokens: int = Field(
        default=1024,
        description="Maximum tokens for generated response.",
    )

    # Embedding and vector storage parameters
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Dense embedding model name or path.",
    )
    embedding_dim: int = Field(
        default=384,
        description="Dimension of embedding vectors.",
    )
    data_dir: Path = Field(
        default=Path("data"),
        description="Base storage directory for data.",
    )
    docs_dir: Path = Field(
        default=Path("data/documents"),
        description="Directory where uploaded documents are stored.",
    )
    vector_db_dir: Path = Field(
        default=Path("data/vector_store"),
        description="Directory where vector index is persisted.",
    )

    # Vector backend selection: "qdrant" (default) or "local" (JSON + NumPy fallback)
    vector_backend: str = Field(
        default="qdrant",
        description='Vector store backend: "qdrant" or "local".',
    )
    # Qdrant embedded mode runs locally with no server; "server" talks to a Qdrant service.
    qdrant_mode: str = Field(
        default="server",
        description='Qdrant deployment mode: "embedded" or "server".',
    )
    qdrant_path: Path = Field(
        default=Path("data/qdrant"),
        description="Local directory for Qdrant embedded storage.",
    )
    qdrant_url: str = Field(
        default="http://localhost:6333",
        description="Qdrant server URL when qdrant_mode='server'.",
    )
    qdrant_collection: str = Field(
        default="notebooklm_chunks",
        description="Qdrant collection name for document chunks.",
    )

    # Chunking and retrieval parameters
    chunk_size: int = Field(
        default=600,
        description="Target chunk size in characters.",
    )
    chunk_overlap: int = Field(
        default=120,
        description="Chunk overlap in characters.",
    )
    top_k: int = Field(
        default=4,
        description="Number of top chunks to retrieve per query.",
    )
    min_relevance_score: float = Field(
        default=0.15,
        description="Minimum cosine relevance threshold for document grading.",
    )
    max_subqueries: int = Field(
        default=3,
        description="Maximum decomposed subqueries for complex questions.",
    )
    max_retrieval_hops: int = Field(
        default=2,
        description="Maximum iterative retrieval hops for self-correction.",
    )

    def ensure_directories(self) -> None:
        """Ensure all storage directories exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.vector_db_dir.mkdir(parents=True, exist_ok=True)
        self.qdrant_path.mkdir(parents=True, exist_ok=True)


# Global default configuration instance
config = SystemConfig()
config.ensure_directories()
