"""Markdown-aware document parsing and chunking.

The ingestion pipeline converts every document to Markdown and then splits it
on ``#``/``##``/``###`` section boundaries.  Tables and paragraphs stay
together whenever possible, and each chunk is prefixed with its hierarchical
header path (for example ``[Policy > Leave > Sick Leave]``) so retrieved
context is self-describing.
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import Iterable, List, Sequence, Tuple

from ingestion.parser import extract_markdown_from_pdf, sha256_text

logger = logging.getLogger(__name__)

_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


@dataclass
class Chunk:
    """A single retrievable unit of document text."""

    chunk_id: str
    doc_name: str
    content: str
    chunk_index: int
    total_chunks: int
    metadata: dict = field(default_factory=dict)
    section_path: str = ""
    doc_id: str = ""


@dataclass(frozen=True)
class _Block:
    section_path: Tuple[str, ...]
    text: str
    kind: str = "paragraph"


# ── Legacy plain-text chunker ───────────────────────────────────


def chunk_text(text: str, doc_name: str, chunk_size: int = 500, overlap: int = 50) -> List[Chunk]:
    """Chunk plain text using paragraph boundaries.

    Kept for backwards compatibility.  New ingestion code should use
    :func:`chunk_markdown_document`.
    """
    if not text or not text.strip():
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    raw: list[str] = []
    current = ""

    for para in paragraphs:
        if current and len(current) + len(para) + 2 > chunk_size:
            raw.append(current.strip())
            current = current[-overlap:] + "\n\n" + para if overlap else para
        else:
            current = current + "\n\n" + para if current else para

    if current.strip():
        raw.append(current.strip())

    total = len(raw)
    chunks = [
        Chunk(
            chunk_id=str(uuid.uuid4()),
            doc_name=doc_name,
            content=body,
            chunk_index=index,
            total_chunks=total,
            metadata={"doc_name": doc_name},
        )
        for index, body in enumerate(raw)
    ]
    average = sum(len(chunk.content) for chunk in chunks) // max(total, 1)
    logger.info("'%s' → %d chunks (avg %d chars)", doc_name, total, average)
    return chunks


# ── Markdown-aware chunker ──────────────────────────────────────


def chunk_markdown_document(
    markdown: str,
    doc_name: str,
    max_chars: int = 1200,
    overlap: int = 150,
    doc_id: str | None = None,
) -> List[Chunk]:
    """Split Markdown into header-aware, overlapping chunks.

    Args:
        markdown: Document converted to Markdown.
        doc_name: Human-readable document name.
        max_chars: Maximum characters in a chunk including the header prefix.
        overlap: Character overlap carried between adjacent chunks in a section.
        doc_id: Optional stable document id; defaults to the Markdown SHA-256.

    Returns:
        Ordered list of :class:`Chunk` objects with deterministic ids.
    """
    if not markdown or not markdown.strip():
        return []

    max_chars = max(200, int(max_chars))
    overlap = max(0, min(int(overlap), max_chars // 2))
    document_id = doc_id or sha256_text(markdown)

    blocks = list(_parse_markdown_blocks(markdown))
    if not blocks:
        return []

    raw_chunks = _pack_blocks(blocks, max_chars=max_chars, overlap=overlap)
    total = len(raw_chunks)
    chunks: list[Chunk] = []

    for index, (section_path, body) in enumerate(raw_chunks):
        prefix = _header_prefix(section_path)
        content = f"{prefix}{body}".strip()
        path_label = " > ".join(section_path)
        chunks.append(
            Chunk(
                chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{index}")),
                doc_name=doc_name,
                content=content,
                chunk_index=index,
                total_chunks=total,
                metadata={
                    "doc_name": doc_name,
                    "doc_id": document_id,
                    "section_path": path_label,
                },
                section_path=path_label,
                doc_id=document_id,
            )
        )

    average = sum(len(chunk.content) for chunk in chunks) // max(total, 1)
    logger.info(
        "'%s' → %d markdown chunks (avg %d chars, max %d)",
        doc_name,
        total,
        average,
        max_chars,
    )
    return chunks


def _parse_markdown_blocks(markdown: str) -> Iterable[_Block]:
    """Yield Markdown blocks annotated with their active header path."""
    header_stack: list[Tuple[int, str]] = []
    buffer: list[str] = []
    in_fence = False

    def current_path() -> Tuple[str, ...]:
        return tuple(title for _, title in header_stack)

    def flush() -> _Block | None:
        if not buffer:
            return None
        text = "\n".join(buffer).strip()
        buffer.clear()
        if not text:
            return None
        return _Block(section_path=current_path(), text=text, kind=_block_kind(text))

    for raw_line in markdown.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line.rstrip()

        if line.strip().startswith("```"):
            buffer.append(line)
            in_fence = not in_fence
            if not in_fence:
                block = flush()
                if block:
                    yield block
            continue

        if in_fence:
            buffer.append(line)
            continue

        if not line.strip():
            block = flush()
            if block:
                yield block
            continue

        header = _HEADER_RE.match(line.strip())
        if header:
            block = flush()
            if block:
                yield block

            level = len(header.group(1))
            title = _clean_header(header.group(2))
            while header_stack and header_stack[-1][0] >= level:
                header_stack.pop()
            header_stack.append((level, title))
            continue

        buffer.append(line)

    block = flush()
    if block:
        yield block


def _clean_header(title: str) -> str:
    """Strip common inline Markdown from a header title."""
    return re.sub(r"[*_`]", "", title).strip()


def _block_kind(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    if lines and all(line.lstrip().startswith("|") for line in lines):
        return "table"
    if lines and all(_LIST_RE.match(line) for line in lines):
        return "list"
    if text.lstrip().startswith("```"):
        return "code"
    return "paragraph"


def _header_prefix(section_path: Sequence[str]) -> str:
    if not section_path:
        return ""
    return f"[{' > '.join(section_path)}]\n\n"


def _pack_blocks(
    blocks: Sequence[_Block], max_chars: int, overlap: int
) -> List[Tuple[Tuple[str, ...], str]]:
    """Pack blocks into chunk bodies without crossing section boundaries."""
    packed: list[Tuple[Tuple[str, ...], str]] = []
    current_path: Tuple[str, ...] = ()
    current_blocks: list[str] = []
    current_len = 0

    def budget() -> int:
        prefix_len = len(_header_prefix(current_path))
        return max(120, max_chars - prefix_len)

    def flush(carry_overlap: bool) -> None:
        nonlocal current_blocks, current_len
        if not current_blocks:
            return
        body = "\n\n".join(current_blocks).strip()
        if body:
            packed.append((current_path, body))
        if carry_overlap and overlap > 0 and len(body) > overlap:
            tail = body[-overlap:].strip()
        else:
            tail = ""
        current_blocks = [tail] if tail else []
        current_len = len(tail)

    for block in blocks:
        if block.section_path != current_path:
            flush(carry_overlap=False)
            current_path = block.section_path

        limit = budget()
        pieces = _split_block(block.text, limit)

        for piece in pieces:
            if not piece.strip():
                continue
            piece_len = len(piece)
            if current_blocks and current_len + 2 + piece_len > limit:
                flush(carry_overlap=True)
                # The overlap tail may be too large to keep alongside this piece.
                if current_blocks and current_len + 2 + piece_len > limit:
                    current_blocks = []
                    current_len = 0

            current_len += (2 if current_blocks else 0) + piece_len
            current_blocks.append(piece)

    flush(carry_overlap=False)
    return packed


def _split_block(text: str, max_len: int) -> List[str]:
    """Split an over-sized block while preserving tables where possible."""
    text = text.strip()
    if len(text) <= max_len:
        return [text]

    lines = text.splitlines()
    if lines and all(line.lstrip().startswith("|") for line in lines):
        return _split_table(lines, max_len)

    units: list[str] = []
    for line in lines:
        if len(line) <= max_len:
            units.append(line)
        else:
            units.extend(_split_long_line(line, max_len))

    return _greedy_pack(units, max_len, joiner="\n")


def _split_long_line(line: str, max_len: int) -> List[str]:
    """Split a long paragraph line by sentence, then by hard character limit."""
    sentences = [part.strip() for part in _SENTENCE_RE.split(line) if part.strip()]
    pieces: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_len:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(_hard_split(sentence, max_len))
            continue

        candidate = f"{current} {sentence}".strip()
        if current and len(candidate) > max_len:
            pieces.append(current)
            current = sentence
        else:
            current = candidate

    if current:
        pieces.append(current)
    return pieces or _hard_split(line, max_len)


def _hard_split(text: str, max_len: int) -> List[str]:
    pieces: list[str] = []
    remaining = text.strip()
    while len(remaining) > max_len:
        cut = remaining.rfind(" ", 0, max_len)
        if cut <= 0:
            cut = max_len
        pieces.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def _greedy_pack(units: Sequence[str], max_len: int, joiner: str = "\n") -> List[str]:
    """Greedily pack units into strings no longer than ``max_len``."""
    pieces: list[str] = []
    current: list[str] = []
    current_len = 0

    for unit in units:
        unit = unit.rstrip()
        if not unit:
            continue
        added = len(unit) + (len(joiner) if current else 0)
        if current and current_len + added > max_len:
            pieces.append(joiner.join(current).strip())
            current = [unit]
            current_len = len(unit)
        else:
            current.append(unit)
            current_len += added

    if current:
        pieces.append(joiner.join(current).strip())
    return [piece for piece in pieces if piece]


def _split_table(lines: Sequence[str], max_len: int) -> List[str]:
    """Split a large table by rows, repeating its header rows."""
    header_count = 1
    if len(lines) > 1 and _TABLE_SEPARATOR_RE.match(lines[1]):
        header_count = 2

    header = list(lines[:header_count])
    body = list(lines[header_count:])
    header_len = sum(len(line) for line in header) + header_count
    available = max(40, max_len - header_len)

    row_groups = _greedy_pack(body, available, joiner="\n")
    return ["\n".join(header + group.splitlines()).strip() for group in row_groups]


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Backwards-compatible PDF extraction returning Markdown."""
    return extract_markdown_from_pdf(pdf_bytes)
