"""One-off migration / backfill: legacy local VectorStore -> Qdrant.

Reads an existing legacy store directory (``chunks_metadata.json`` +
``embeddings.npy``), optionally re-embeds, and upserts every chunk into a
Qdrant collection. Safe to re-run: point IDs are deterministic UUID5 of
``chunk_id`` so repeated runs are idempotent.

Example::

    python scripts/migrate_to_qdrant.py \
        --source-dir data/vector_store \
        --qdrant-mode embedded \
        --qdrant-path data/qdrant \
        --collection notebooklm_chunks

Re-embed (ignore stored embeddings.npy)::

    python scripts/migrate_to_qdrant.py --re-embed
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# Make `local_notebooklm` importable when run as a standalone script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from local_notebooklm.config import config  # noqa: E402
from local_notebooklm.embeddings import EmbeddingEngine  # noqa: E402
from local_notebooklm.qdrant_store import QdrantVectorStore  # noqa: E402
from local_notebooklm.vector_store import DocumentChunk  # noqa: E402

logger = logging.getLogger("migrate_to_qdrant")


def load_legacy_store(
    source_dir: Path,
) -> tuple[list[DocumentChunk], Optional[np.ndarray]]:
    """Load chunks + dense embeddings from a legacy local VectorStore directory."""
    metadata_file = source_dir / "chunks_metadata.json"
    vectors_file = source_dir / "embeddings.npy"

    if not metadata_file.exists():
        raise FileNotFoundError(f"chunks_metadata.json not found in {source_dir}")

    with open(metadata_file, "r", encoding="utf-8") as f:
        raw_chunks = json.load(f)
    chunks = [DocumentChunk(**item) for item in raw_chunks]

    embeddings: Optional[np.ndarray] = None
    if vectors_file.exists():
        try:
            embeddings = np.load(vectors_file).astype(np.float32)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load %s (%s); will re-embed.", vectors_file, exc)
            embeddings = None

    return chunks, embeddings


def migrate(
    source_dir: Path,
    *,
    re_embed: bool = False,
    batch_size: int = 64,
    collection_name: Optional[str] = None,
    store: Optional[QdrantVectorStore] = None,
) -> dict[str, int]:
    """Migrate a legacy store directory into Qdrant. Returns counts. Returns dict."""
    chunks, embeddings = load_legacy_store(source_dir)
    total = len(chunks)

    if total == 0:
        logger.warning("No chunks found in %s; nothing to migrate.", source_dir)
        return {"total": 0, "upserted": 0}

    dim = config.embedding_dim
    need_reembed = re_embed or embeddings is None
    if not need_reembed:
        # Re-embed if stored vectors don't match count or dimensionality.
        if embeddings.shape[0] != total:
            logger.warning(
                "embeddings.npy rows (%d) != chunks (%d); re-embedding.",
                embeddings.shape[0],
                total,
            )
            need_reembed = True
        elif embeddings.ndim != 2 or embeddings.shape[1] != dim:
            logger.warning(
                "embeddings.npy dim (%s) != expected %d; re-embedding.",
                embeddings.shape,
                dim,
            )
            need_reembed = True

    if need_reembed:
        logger.info("Re-embedding %d chunks with %s ...", total, config.embedding_model_name)
        engine = EmbeddingEngine.get_instance()
        embeddings = engine.embed_texts([c.text for c in chunks])
    else:
        logger.info("Reusing stored embeddings.npy (%d x %d).", embeddings.shape[0], embeddings.shape[1])

    qstore = store or QdrantVectorStore(collection_name=collection_name)
    qstore.add_chunks(chunks, embeddings=embeddings, batch_size=batch_size)

    logger.info("Migration complete: %d chunks upserted into '%s'.", total, qstore.collection_name)
    return {"total": total, "upserted": total}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Migrate legacy local vector store -> Qdrant.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=config.vector_db_dir,
        help="Legacy store dir containing chunks_metadata.json + embeddings.npy.",
    )
    parser.add_argument("--re-embed", action="store_true", help="Re-embed texts instead of reusing embeddings.npy.")
    parser.add_argument("--batch-size", type=int, default=64, help="Upsert batch size.")
    parser.add_argument("--collection", type=str, default=None, help="Qdrant collection name.")
    parser.add_argument("--qdrant-mode", type=str, default=None, choices=["embedded", "server"], help="Qdrant mode.")
    parser.add_argument("--qdrant-path", type=Path, default=None, help="Qdrant embedded storage path.")
    parser.add_argument("--qdrant-url", type=str, default=None, help="Qdrant server URL.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    # Apply CLI overrides onto config.
    if args.qdrant_mode:
        config.qdrant_mode = args.qdrant_mode
    if args.qdrant_path:
        config.qdrant_path = args.qdrant_path
    if args.qdrant_url:
        config.qdrant_url = args.qdrant_url

    try:
        result = migrate(
            args.source_dir,
            re_embed=args.re_embed,
            batch_size=args.batch_size,
            collection_name=args.collection,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Migration failed: %s", exc)
        return 1

    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
