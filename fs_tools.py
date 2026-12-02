"""
fs_tools.py - Sandboxed filesystem tools for the AI Resume Assistant.

Four tools: read_file, list_files, write_file, search_in_file.
Every function returns plain Python data (dicts / lists of dicts) that can be
serialised with json.dumps(), and never raises for expected problems such as a
missing file, an unsupported format or an empty keyword.

SECURITY: every path is resolved and checked so that it must stay inside
PROJECT_ROOT (the folder that contains this file). Paths such as
'../../etc/passwd' or '/content/sample_data' are refused. Writing is further
limited to .txt/.md files inside the 'summaries' folder, so the model can never
overwrite your source code, README.md, requirements.txt or the resumes.
"""

import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pymupdf  # PyMuPDF (older tutorials call this "fitz") - PDF text extraction
from docx import Document  # python-docx - DOCX text extraction

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent   # the AI_Resume_Assistant folder
ALLOWED_WRITE_EXTENSIONS = {".txt", ".md"}        # write_file may only create these
WRITE_DIR_NAME = "summaries"                      # write_file may only write inside this folder
MAX_CHARS_RETURNED = 15_000                       # cap on text returned by read_file
MAX_SEARCH_MATCHES = 20                           # cap on snippets returned by search
DEFAULT_CONTEXT_CHARS = 80                        # characters of context on each side


class FileToolError(Exception):
    """An expected, explainable problem (bad path, unsupported type, ...)."""


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def _error(message: str, error_type: str = "file_error") -> dict[str, Any]:
    return {"success": False, "error_type": error_type, "error": message}


def _resolve_safe_path(path_str: str) -> Path:
    """Turn user/LLM supplied text into an absolute Path inside PROJECT_ROOT."""
    if not isinstance(path_str, str) or not path_str.strip():
        raise FileToolError("Path must be a non-empty string.")
    try:
        candidate = Path(path_str.strip())
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        resolved = candidate.resolve()  # also collapses '..' and follows symlinks
    except (ValueError, OSError) as exc:
        raise FileToolError(f"Invalid path: {exc}") from exc
    if resolved != PROJECT_ROOT and PROJECT_ROOT not in resolved.parents:
        raise FileToolError(
            f"Access denied: '{path_str}' is outside the project directory."
        )
    return resolved


def _relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def _format_time(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")


def _file_metadata(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "filename": path.name,
        "path": _relative(path),
        "extension": path.suffix.lower(),
        "size_bytes": stat.st_size,
        "size_kb": round(stat.st_size / 1024, 2),
        "last_modified": _format_time(stat.st_mtime),
    }


# --------------------------------------------------------------------------
# Text extraction (one small function per format)
# --------------------------------------------------------------------------
def _extract_pdf(path: Path) -> tuple[str, dict[str, Any]]:
    with pymupdf.open(str(path)) as doc:
        if doc.needs_pass:
            raise FileToolError("This PDF is password protected.")
        pages = [page.get_text() for page in doc]
    return "\n".join(pages).strip(), {"page_count": len(pages)}


def _extract_docx(path: Path) -> tuple[str, dict[str, Any]]:
    document = Document(str(path))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:  # resumes often use tables for layout
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts).strip(), {"paragraph_count": len(document.paragraphs)}


def _extract_txt(path: Path) -> tuple[str, dict[str, Any]]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")  # never fails
    return text.strip(), {}


EXTRACTORS = {".pdf": _extract_pdf, ".docx": _extract_docx, ".txt": _extract_txt}


def _load_text(path: Path) -> tuple[str, dict[str, Any]]:
    """Validate the file and return (text, extra_metadata)."""
    if not path.exists():
        raise FileToolError(f"File not found: {_relative(path)}")
    if not path.is_file():
        raise FileToolError(f"Not a file: {_relative(path)}")
    extension = path.suffix.lower()
    if extension not in EXTRACTORS:
        raise FileToolError(
            f"Unsupported file type '{extension or '(none)'}'. "
            f"Supported types: {', '.join(sorted(EXTRACTORS))}"
        )
    return EXTRACTORS[extension](path)


# --------------------------------------------------------------------------
# Tool 1: read_file
# --------------------------------------------------------------------------
def read_file(filepath: str) -> dict[str, Any]:
    """Read a .pdf, .docx or .txt file and return its text plus metadata."""
    try:
        path = _resolve_safe_path(filepath)
        text, extra = _load_text(path)
        result: dict[str, Any] = {
            "success": True,
            **_file_metadata(path),
            **extra,
            "char_count": len(text),
            "truncated": len(text) > MAX_CHARS_RETURNED,
            "content": text[:MAX_CHARS_RETURNED],
        }
        if not text:
            result["warning"] = (
                "No text could be extracted. A scanned (image-only) PDF would need OCR."
            )
        return result
    except FileToolError as exc:
        return _error(str(exc), "file_error")
    except Exception as exc:  # corrupt file, permission problem, ...
        return _error(f"Could not read file: {type(exc).__name__}: {exc}", "unexpected_error")


# --------------------------------------------------------------------------
# Tool 2: list_files
# --------------------------------------------------------------------------
def list_files(directory: str, extension: Optional[str] = None) -> list[dict[str, Any]]:
    """
    List files in a directory (not recursive), optionally filtered by extension.
    Returns a list of metadata dicts. On failure, returns a one-item list that
    contains an error dict (so the return type is always a list).
    """
    try:
        folder = _resolve_safe_path(directory)
        if not folder.exists():
            raise FileToolError(f"Directory not found: {directory}")
        if not folder.is_dir():
            raise FileToolError(f"Not a directory: {directory}")

        ext_filter = None
        if extension and extension.strip():
            ext_filter = extension.strip().lower()
            if not ext_filter.startswith("."):
                ext_filter = "." + ext_filter

        results = []
        for entry in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file() or entry.name.startswith("."):
                continue
            if ext_filter and entry.suffix.lower() != ext_filter:
                continue
            results.append(_file_metadata(entry))
        return results
    except FileToolError as exc:
        return [_error(str(exc), "file_error")]
    except Exception as exc:
        return [_error(f"Could not list files: {type(exc).__name__}: {exc}", "unexpected_error")]


# --------------------------------------------------------------------------
# Tool 3: write_file
# --------------------------------------------------------------------------
def write_file(filepath: str, content: str) -> dict[str, Any]:
    """
    Write text to a .txt or .md file inside the 'summaries' folder.
    Missing parent folders (for example summaries/team_a/) are created automatically.
    """
    try:
        path = _resolve_safe_path(filepath)
        if path.suffix.lower() not in ALLOWED_WRITE_EXTENSIONS:
            raise FileToolError(
                f"Cannot write '{path.suffix or '(none)'}' files. "
                f"Allowed: {', '.join(sorted(ALLOWED_WRITE_EXTENSIONS))}"
            )
        write_root = (PROJECT_ROOT / WRITE_DIR_NAME).resolve()
        if write_root not in path.parents:
            raise FileToolError(
                f"Writing is only allowed inside the '{WRITE_DIR_NAME}/' folder "
                f"(refused: '{filepath}'). Example: '{WRITE_DIR_NAME}/resume_summary.txt'"
            )
        if not isinstance(content, str) or not content.strip():
            raise FileToolError("Content must be a non-empty string.")
        if path.is_dir():
            raise FileToolError(f"'{filepath}' is a directory, not a file.")

        existed = path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)  # create folders automatically
        path.write_text(content, encoding="utf-8")
        return {
            "success": True,
            "message": f"Wrote {len(content)} characters to {_relative(path)}",
            "overwrote_existing": existed,
            **_file_metadata(path),
        }
    except FileToolError as exc:
        return _error(str(exc), "file_error")
    except Exception as exc:
        return _error(f"Could not write file: {type(exc).__name__}: {exc}", "unexpected_error")


# --------------------------------------------------------------------------
# Tool 4: search_in_file
# --------------------------------------------------------------------------
def search_in_file(
    filepath: str, keyword: str, context_chars: int = DEFAULT_CONTEXT_CHARS
) -> dict[str, Any]:
    """Case-insensitive keyword search that returns snippets with context."""
    try:
        if not isinstance(keyword, str) or not keyword.strip():
            raise FileToolError("Keyword must not be empty.")
        keyword = keyword.strip()

        path = _resolve_safe_path(filepath)
        text, _ = _load_text(path)

        pattern = re.compile(re.escape(keyword), re.IGNORECASE)  # literal, case-insensitive
        matches = []
        total = 0
        for m in pattern.finditer(text):
            total += 1
            if len(matches) >= MAX_SEARCH_MATCHES:
                continue  # keep counting, stop storing snippets
            start = max(0, m.start() - context_chars)
            end = min(len(text), m.end() + context_chars)
            snippet = " ".join(text[start:end].split())  # collapse newlines/spaces
            if start > 0:
                snippet = "..." + snippet
            if end < len(text):
                snippet += "..."
            matches.append(
                {
                    "match_number": total,
                    "matched_text": m.group(0),
                    "line_number": text.count("\n", 0, m.start()) + 1,
                    "context": snippet,
                }
            )
        return {
            "success": True,
            "filename": path.name,
            "path": _relative(path),
            "keyword": keyword,
            "found": total > 0,
            "match_count": total,
            "matches_returned": len(matches),
            "matches": matches,
        }
    except FileToolError as exc:
        return _error(str(exc), "file_error")
    except Exception as exc:
        return _error(f"Could not search file: {type(exc).__name__}: {exc}", "unexpected_error")
