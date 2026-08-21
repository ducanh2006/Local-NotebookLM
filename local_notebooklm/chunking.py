"""Recursive text chunker preserving page and section hierarchy."""

from __future__ import annotations

import logging
from typing import Optional
from local_notebooklm.config import config
from local_notebooklm.document_loader import ParsedDocument
from local_notebooklm.vector_store import DocumentChunk

logger = logging.getLogger("local_notebooklm.chunking")


class RecursiveChunker:
    """Hierarchical text chunker using recursive delimiter splitting."""

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        separators: Optional[list[str]] = None,
    ) -> None:
        self.chunk_size = chunk_size or config.chunk_size
        self.chunk_overlap = chunk_overlap or config.chunk_overlap
        self.separators = separators or [
            "\n\n",
            "\n",
            ". ",
            "! ",
            "? ",
            "; ",
            ", ",
            " ",
            "",
        ]

    def _split_text_recursive(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using hierarchy of separators until size fits."""
        final_chunks: list[str] = []

        # Base case: text is already within target size
        if len(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        # Find the highest priority separator present in text
        separator = separators[-1]
        new_separators: list[str] = []
        for i, sep in enumerate(separators):
            if sep == "":
                separator = ""
                break
            if sep in text:
                separator = sep
                new_separators = separators[i + 1 :]
                break

        # Split text by selected separator
        splits = text.split(separator) if separator else list(text)

        # Merge splits into chunks respecting chunk_size and chunk_overlap
        current_chunk: list[str] = []
        current_length = 0

        for split in splits:
            split_len = len(split) + (len(separator) if current_chunk else 0)
            if current_length + split_len <= self.chunk_size:
                current_chunk.append(split)
                current_length += split_len
            else:
                if current_chunk:
                    merged = separator.join(current_chunk).strip()
                    if merged:
                        final_chunks.append(merged)

                    # Build overlap from trailing components
                    overlap_chunk: list[str] = []
                    overlap_len = 0
                    for item in reversed(current_chunk):
                        if (
                            overlap_len + len(item) + len(separator)
                            <= self.chunk_overlap
                        ):
                            overlap_chunk.insert(0, item)
                            overlap_len += len(item) + len(separator)
                        else:
                            break
                    current_chunk = overlap_chunk
                    current_length = overlap_len

                # If a single split is larger than chunk_size, split recursively
                if len(split) > self.chunk_size and new_separators:
                    sub_chunks = self._split_text_recursive(split, new_separators)
                    final_chunks.extend(sub_chunks)
                else:
                    current_chunk.append(split)
                    current_length += len(split)

        if current_chunk:
            merged = separator.join(current_chunk).strip()
            if merged:
                final_chunks.append(merged)

        return final_chunks

    def chunk_document(self, document: ParsedDocument) -> list[DocumentChunk]:
        """Chunk a parsed document into structured DocumentChunks with metadata."""
        chunks: list[DocumentChunk] = []
        chunk_counter = 1

        for page in document.pages:
            if not page.text.strip():
                continue

            text_splits = self._split_text_recursive(page.text, self.separators)
            for split in text_splits:
                if not split.strip():
                    continue

                chunk_id = f"{document.doc_id}_c{chunk_counter:04d}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=document.doc_id,
                        filename=document.filename,
                        page_number=page.page_number,
                        section_title=page.section_title,
                        text=split,
                        metadata={
                            "char_length": len(split),
                            "file_type": document.file_type,
                        },
                    )
                )
                chunk_counter += 1

        logger.info(
            "Document %s chunked into %d segments.", document.filename, len(chunks)
        )
        return chunks
