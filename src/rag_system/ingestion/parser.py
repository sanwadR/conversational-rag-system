"""PDF text extraction using PyMuPDF.

We extract text PAGE BY PAGE so every chunk always remembers which page it came from.
(In Phase 4, we'll upgrade this to layout-aware parsing for tables and multi-column PDFs.)
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from rag_system.schemas import PageText


def clean_text(raw: str) -> str:
    """Lightly normalize whitespace without destroying paragraph breaks."""
    # Convert Windows/old-Mac newlines to Unix newlines
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse runs of spaces/tabs inside a line
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ consecutive newlines down to a single blank line
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_pdf(pdf_path: Path) -> list[PageText]:
    """Extract text page-by-page from a single PDF file.

    Skips empty pages and prints a helpful warning if a PDF looks scanned (image-only).
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages: list[PageText] = []
    with pymupdf.open(pdf_path) as doc:
        for index, page in enumerate(doc):
            raw_text = page.get_text("text")
            cleaned = clean_text(raw_text)
            if not cleaned:
                continue
            pages.append(
                PageText(
                    source=pdf_path.name,
                    page_number=index + 1,  # 1-indexed for human-readable citations
                    text=cleaned,
                )
            )

    if not pages:
        print(
            f"[warning] No extractable text found in '{pdf_path.name}'. "
            "It may be a scanned image-only PDF (OCR will be covered in Phase 4)."
        )

    return pages


def collect_pdfs(target: Path) -> list[Path]:
    """Return a sorted list of PDF files from either a single file or a directory."""
    if target.is_file():
        if target.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a .pdf file, got: {target}")
        return [target]
    if target.is_dir():
        pdfs = sorted(p for p in target.rglob("*.pdf") if p.is_file())
        if not pdfs:
            raise ValueError(f"No .pdf files found inside directory: {target}")
        return pdfs
    raise FileNotFoundError(f"Path does not exist: {target}")
