"""Document parsing utilities.

PDFs are converted to GitHub-flavoured Markdown with ``pymupdf4llm`` so
headings, lists and tables survive ingestion.  Markdown and plain-text files
are decoded as-is.  Every document is fingerprinted with SHA-256 so repeated
uploads can be skipped safely.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}

_UPPERCASE_HEADING = re.compile(r"^[A-Z][A-Z0-9 &/,'()\-]{2,80}$")


@dataclass(frozen=True)
class ParsedDocument:
    """A parsed document plus its content fingerprint."""

    doc_name: str
    extension: str
    markdown: str
    doc_id: str
    size_bytes: int


def sha256_bytes(data: bytes) -> str:
    """Return the hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Return the hex SHA-256 digest of UTF-8 encoded text."""
    return sha256_bytes(text.encode("utf-8"))


def extract_markdown_from_pdf(pdf_bytes: bytes) -> str:
    """Convert PDF bytes to Markdown, preserving headings, lists and tables."""
    try:
        import fitz  # PyMuPDF
        import pymupdf4llm

        document = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            markdown = pymupdf4llm.to_markdown(document)
        finally:
            document.close()
        if markdown and markdown.strip():
            return markdown
    except ImportError:
        logger.warning("pymupdf4llm/PyMuPDF not installed — using plain-text fallback")
    except Exception as exc:  # pragma: no cover - depends on PDF content
        logger.warning("pymupdf4llm conversion failed (%s) — using fallback", exc)

    return _fallback_pdf_markdown(pdf_bytes)


def _fallback_pdf_markdown(pdf_bytes: bytes) -> str:
    """Best-effort Markdown conversion using PyMuPDF's plain text extractor."""
    try:
        import fitz

        document = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages = [page.get_text("text") for page in document]
        document.close()
        return "\n\n".join(_plain_text_to_markdown(page) for page in pages).strip()
    except ImportError:
        logger.error("PyMuPDF is not installed. Run: pip install pymupdf")
        return ""
    except Exception as exc:
        logger.error("PDF extraction failed: %s", exc)
        return ""


def _plain_text_to_markdown(text: str) -> str:
    """Add lightweight Markdown structure to plain text extracted from a PDF."""
    blocks: list[str] = []
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append("\n".join(paragraph).strip())
            paragraph.clear()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            flush_paragraph()
            continue

        if _UPPERCASE_HEADING.match(line):
            flush_paragraph()
            title = line.title()
            blocks.append(f"## {title}")
            continue

        if line.startswith(("- ", "* ", "+ ")) or re.match(r"^\d+[.)]\s+", line):
            flush_paragraph()
            blocks.append(line)
            continue

        paragraph.append(line)

    flush_paragraph()
    return "\n\n".join(block for block in blocks if block)


def parse_document(filename: str, data: bytes) -> ParsedDocument:
    """Parse an uploaded document and return Markdown plus a SHA-256 id.

    Raises:
        ValueError: if the extension is unsupported or the file is empty.
    """
    if not data:
        raise ValueError("File is empty")

    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{extension}'. Use: {supported}")

    if extension == ".pdf":
        markdown = extract_markdown_from_pdf(data)
    else:
        markdown = _decode_text(data)
        if extension in {".md", ".markdown"}:
            # Keep the author's Markdown intact; normalise line endings only.
            markdown = markdown.replace("\r\n", "\n").replace("\r", "\n")

    if not markdown or not markdown.strip():
        raise ValueError("No extractable text found in document")

    return ParsedDocument(
        doc_name=Path(filename).stem,
        extension=extension,
        markdown=markdown.strip(),
        doc_id=sha256_bytes(data),
        size_bytes=len(data),
    )


def _decode_text(data: bytes) -> str:
    """Decode text files defensively (UTF-8 first, then Latin-1)."""
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", "ignore")


def parse_text(content: str, doc_name: str) -> Tuple[str, str]:
    """Return ``(markdown, doc_id)`` for direct text ingestion."""
    if not content or not content.strip():
        raise ValueError("Content cannot be empty")
    normalized = content.replace("\r\n", "\n").replace("\r", "\n").strip()
    return normalized, sha256_text(normalized)
