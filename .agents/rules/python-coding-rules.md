---
trigger: always_on
---

# Python Coding Rules (Backend)

These coding standards apply to all Python code written for the EduQuest backend.

## 1. Style & Formatting
- **PEP 8 Compliance:** All Python code MUST strictly adhere to the [PEP 8](https://peps.python.org/pep-0008/) style guide.
- **Indentation:** Use 4 spaces per indentation level. Do not use tabs.
- **Line Length:** Limit all lines to a maximum of 88 characters (Black formatter standard).
- **Quotes:** Always use double quotes (`" "`) instead of single quotes (`' '`) in most cases.
- **Imports:** Group imports in the following order:
  1. Standard library imports
  2. Related third-party imports (e.g., `fastapi`, `pydantic`)
  3. Local application/library specific imports
  Separate each group with a blank line.

## 2. Typing & Annotations
- **Type Hints:** Use type hints for all function arguments and return types (e.g., `def parse_md(file_path: str) -> list[dict[str, Any]]:`).
- **Future Annotations:** Include `from __future__ import annotations` at the top of files to use modern type hinting syntax (e.g., `list[str]`, `dict[str, Any]`, `str | None`).
- **Pydantic:** Use `pydantic.BaseModel` for data validation and request/response models.

## 3. Framework specific (FastAPI)
- **Path Operations:** Use clear and descriptive names for endpoints and functions.
- **Error Handling:** Raise `HTTPException` with appropriate status codes (e.g., 404 for not found, 400 for bad request) instead of generic exceptions.
- **File System Operations:** Use `pathlib.Path` for all file path manipulations instead of the older `os.path` module.
- **Atomic Operations:** When modifying JSON storage files (e.g., `history.json`), always use atomic write operations (using `tempfile` and `replace`) to prevent data corruption.

## 4. Documentation
- **Docstrings:** Write descriptive docstrings for modules, classes, and complex functions using triple quotes `"""`.
- **Comments:** Use inline comments sparingly. Focus on explaining *why* something is done, not *what* is done (the code should be self-explanatory).
