"""Unit tests for DocumentLoader."""

from __future__ import annotations

import tempfile
from pathlib import Path
from local_notebooklm.document_loader import DocumentLoader


def test_load_text_document() -> None:
    """Test loading and parsing a plain text document."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("This is a test document.\nIt contains multiple lines.")
        temp_path = Path(f.name)

    try:
        doc = DocumentLoader.load_document(temp_path)
        assert doc.filename == temp_path.name
        assert doc.file_type == "txt"
        assert len(doc.pages) == 1
        assert "This is a test document." in doc.pages[0].text
        assert doc.char_count > 0
    finally:
        if temp_path.exists():
            temp_path.unlink()


def test_load_markdown_document() -> None:
    """Test loading and parsing a markdown file with sections."""
    md_content = """# Section 1
This is content for section 1.

## Section 2
This is content for section 2.
"""
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
        f.write(md_content)
        temp_path = Path(f.name)

    try:
        doc = DocumentLoader.load_document(temp_path)
        assert doc.file_type == "md"
        assert len(doc.pages) >= 2
        assert any("section 1" in p.text.lower() for p in doc.pages)
        assert any("section 2" in p.text.lower() for p in doc.pages)
    finally:
        if temp_path.exists():
            temp_path.unlink()
