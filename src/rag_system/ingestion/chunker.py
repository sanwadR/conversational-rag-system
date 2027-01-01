"""Sliding-window text chunker written from scratch (zero frameworks).

Two knobs control chunking:
- chunk_size: maximum characters per chunk (e.g., 800 chars ≈ 150–200 tokens).
- chunk_overlap: characters repeated between adjacent chunks (e.g., 150 chars),
  so a sentence sitting on the cut line stays intact in at least one chunk.
"""

from __future__ import annotations

from rag_system.schemas import Chunk, PageText


def _find_smart_end(text: str, start: int, end: int) -> int:
    """Snap `end` slightly backward to a clean boundary (paragraph, sentence, or space).

    This avoids slicing words like 'attention' into 'atte' + 'ntion'.
    Only searches the back half of the window so chunks never shrink too much.
    """
    if end >= len(text):
        return len(text)

    search_from = start + (end - start) // 2
    for separator in ("\n\n", ". ", "? ", "! ", "\n", " "):
        pos = text.rfind(separator, search_from, end)
        if pos != -1:
            return pos + len(separator)
    return end


def _snap_start_forward(text: str, candidate: int, limit: int) -> int:
    """Move an overlap start point slightly forward to the start of a whole word.

    Without this, `end - chunk_overlap` can land inside a word (e.g. 'ad of...').
    """
    if candidate <= 0 or candidate >= limit:
        return candidate
    if text[candidate - 1].isspace():
        return candidate

    next_space = text.find(" ", candidate, limit)
    next_newline = text.find("\n", candidate, limit)
    boundaries = [pos for pos in (next_space, next_newline) if pos != -1]
    if not boundaries:
        return candidate

    pos = min(boundaries) + 1
    while pos < limit and text[pos].isspace():
        pos += 1
    return pos if pos < limit else candidate


def split_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    snap_to_boundary: bool = True,
) -> list[str]:
    """Split a string into overlapping chunks using a sliding window."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total_len = len(cleaned)

    while start < total_len:
        raw_end = min(start + chunk_size, total_len)
        end = _find_smart_end(cleaned, start, raw_end) if snap_to_boundary else raw_end

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break

        # Move forward, stepping back by `chunk_overlap` to create the safety bridge.
        next_start = end - chunk_overlap
        if snap_to_boundary and chunk_overlap > 0:
            next_start = _snap_start_forward(cleaned, next_start, end)
        # Guarantee forward progress even if a boundary snap landed very early.
        if next_start <= start:
            next_start = start + max(1, chunk_size - chunk_overlap)
        start = next_start

    return chunks


def chunk_pages(
    pages: list[PageText],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[Chunk]:
    """Convert extracted PDF pages into `Chunk` objects preserving citation metadata."""
    all_chunks: list[Chunk] = []

    for page in pages:
        pieces = split_text(
            page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for idx, piece in enumerate(pieces):
            chunk_id = f"{page.source}::p{page.page_number}::c{idx}"
            all_chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    source=page.source,
                    page_number=page.page_number,
                    chunk_index=idx,
                    text=piece,
                )
            )

    return all_chunks
