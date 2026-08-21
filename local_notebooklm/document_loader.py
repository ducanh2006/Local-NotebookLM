"""Multi-format document parser supporting PDF, TXT, Markdown, and DOCX."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field

logger = logging.getLogger("local_notebooklm.document_loader")


class DocumentPage(BaseModel):
    """Represents a single page or segment of a parsed document."""

    page_number: int = Field(
        default=1, description="1-indexed page number or section number."
    )
    text: str = Field(description="Extracted textual content.")
    section_title: Optional[str] = Field(
        default=None, description="Extracted heading or section title if found."
    )


class ParsedDocument(BaseModel):
    """Structured representation of a parsed document."""

    doc_id: str = Field(description="Unique document ID.")
    filename: str = Field(description="Original filename.")
    file_path: Path = Field(description="Path to document file on disk.")
    file_type: str = Field(description="File extension type (pdf, txt, md, docx).")
    pages: list[DocumentPage] = Field(
        default_factory=list, description="Pages or sections parsed from document."
    )
    total_pages: int = Field(default=1, description="Total number of pages.")
    char_count: int = Field(default=0, description="Total character count.")


class DocumentLoader:
    """Loader and text extractor for multiple document formats."""

    @staticmethod
    def load_document(file_path: Path, doc_id: Optional[str] = None) -> ParsedDocument:
        """Load and parse document from file path based on extension."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document file does not exist: {path.resolve()}")

        doc_identifier = doc_id or str(uuid.uuid4())[:8]
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            pages = DocumentLoader._parse_pdf(path)
        elif suffix in [".txt", ".text"]:
            pages = DocumentLoader._parse_text(path)
        elif suffix in [".md", ".markdown"]:
            pages = DocumentLoader._parse_markdown(path)
        elif suffix in [".docx", ".doc"]:
            pages = DocumentLoader._parse_docx(path)
        else:
            # Attempt plain text read as fallback
            pages = DocumentLoader._parse_text(path)

        total_chars = sum(len(p.text) for p in pages)
        file_type = suffix.lstrip(".") or "unknown"

        return ParsedDocument(
            doc_id=doc_identifier,
            filename=path.name,
            file_path=path,
            file_type=file_type,
            pages=pages,
            total_pages=len(pages),
            char_count=total_chars,
        )

    @staticmethod
    def _parse_pdf(path: Path) -> list[DocumentPage]:
        """Extract text from PDF pages using pypdf or PyPDF2."""
        pages: list[DocumentPage] = []
        try:
            import pypdf

            reader = pypdf.PdfReader(str(path))
            for i, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                cleaned = text.strip()
                if cleaned:
                    pages.append(DocumentPage(page_number=i, text=cleaned))
        except ImportError:
            try:
                import PyPDF2

                with open(path, "rb") as f:
                    reader = PyPDF2.PdfReader(f)
                    for i, page in enumerate(reader.pages, start=1):
                        text = page.extract_text() or ""
                        cleaned = text.strip()
                        if cleaned:
                            pages.append(DocumentPage(page_number=i, text=cleaned))
            except Exception as exc:
                logger.error("PyPDF2 extraction error: %s", exc)
                raise RuntimeError(f"Failed to parse PDF {path.name}: {exc}") from exc

        if not pages:
            pages.append(
                DocumentPage(
                    page_number=1,
                    text="[Empty document or non-extractable scanned PDF content]",
                )
            )

        return pages

    @staticmethod
    def _parse_text(path: Path) -> list[DocumentPage]:
        """Extract text from a plain text file."""
        try:
            content = path.read_text(encoding="utf-8", errors="replace").strip()
        except Exception as exc:
            logger.error("Error reading text file %s: %s", path, exc)
            raise

        if not content:
            content = "[Empty document]"

        return [DocumentPage(page_number=1, text=content)]

    @staticmethod
    def _parse_markdown(path: Path) -> list[DocumentPage]:
        """Parse markdown file and partition into sections by top-level headers."""
        try:
            content = path.read_text(encoding="utf-8", errors="replace").strip()
        except Exception as exc:
            logger.error("Error reading markdown file %s: %s", path, exc)
            raise

        if not content:
            return [DocumentPage(page_number=1, text="[Empty markdown document]")]

        # Split markdown into sections based on top-level headers (e.g. # or ##)
        lines = content.splitlines()
        sections: list[DocumentPage] = []
        current_title: Optional[str] = None
        current_lines: list[str] = []
        page_idx = 1

        for line in lines:
            if line.startswith("#"):
                if current_lines:
                    text_block = "\n".join(current_lines).strip()
                    if text_block:
                        sections.append(
                            DocumentPage(
                                page_number=page_idx,
                                text=text_block,
                                section_title=current_title,
                            )
                        )
                        page_idx += 1
                    current_lines = []
                current_title = line.lstrip("#").strip()
            current_lines.append(line)

        if current_lines:
            text_block = "\n".join(current_lines).strip()
            if text_block:
                sections.append(
                    DocumentPage(
                        page_number=page_idx,
                        text=text_block,
                        section_title=current_title,
                    )
                )

        return sections if sections else [DocumentPage(page_number=1, text=content)]

    @staticmethod
    def _parse_docx(path: Path) -> list[DocumentPage]:
        """Extract text from DOCX file using python-docx."""
        try:
            import docx

            doc = docx.Document(str(path))
            paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            full_text = "\n\n".join(paragraphs)
            if not full_text:
                full_text = "[Empty docx document]"
            return [DocumentPage(page_number=1, text=full_text)]
        except ImportError:
            logger.warning(
                "python-docx is not installed. Attempting binary text extraction."
            )
            return [
                DocumentPage(
                    page_number=1,
                    text=f"[DOCX format: install python-docx to parse {path.name}]",
                )
            ]
