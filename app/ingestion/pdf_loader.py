"""
PDF Loader: Extract text from PDFs with page-level provenance.

Handles PyMuPDF text extraction, whitespace normalization, and metadata tracking.
"""

import logging
from pathlib import Path
from typing import Optional

import pymupdf

logger = logging.getLogger(__name__)


def extract_pdf_text(pdf_path: str | Path) -> dict[str, any]:
    """
    Extract text from a PDF file, preserving page boundaries.

    Args:
        pdf_path: Path to PDF file

    Returns:
        Dictionary with:
        - pages: List of page texts (1-indexed)
        - num_pages: Total page count
        - filename: Original filename
        - total_chars: Total characters across all pages

    Raises:
        FileNotFoundError: If PDF doesn't exist
        ValueError: If PDF is unreadable or has no pages
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if not pdf_path.suffix.lower() == ".pdf":
        raise ValueError(f"File is not a PDF: {pdf_path}")

    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Failed to open PDF {pdf_path.name}: {e}")

    try:
        if doc.page_count == 0:
            raise ValueError(f"PDF has no pages: {pdf_path.name}")

        pages = []
        total_chars = 0
        num_pages = doc.page_count
        filename = pdf_path.name

        for page_num in range(num_pages):
            try:
                page = doc[page_num]
                text = page.get_text()

                # Normalize whitespace: collapse multiple spaces/newlines
                text = normalize_text(text)

                pages.append(text)
                total_chars += len(text)

                if not text.strip():
                    logger.warning(f"Page {page_num + 1} in {filename} appears empty")

            except Exception as e:
                logger.error(f"Failed to extract page {page_num + 1} from {pdf_path}: {e}")
                pages.append("")  # Append empty page to maintain indexing
    finally:
        doc.close()

    return {
        "pages": pages,
        "num_pages": num_pages,
        "filename": filename,
        "total_chars": total_chars,
    }


def normalize_text(text: str) -> str:
    """
    Normalize extracted PDF text safely.

    - Collapses multiple consecutive spaces to single space
    - Collapses multiple newlines to double newline (preserve paragraphs)
    - Strips leading/trailing whitespace per line
    - Preserves domain terms, numbers, punctuation

    Args:
        text: Raw extracted text

    Returns:
        Normalized text
    """
    if not text:
        return ""

    # Split by lines, strip each, rejoin
    lines = [line.rstrip() for line in text.split("\n")]

    # Remove empty lines but keep structure (double newline for paragraph breaks)
    result_lines = []
    prev_empty = False

    for line in lines:
        if not line.strip():
            if not prev_empty and result_lines:
                result_lines.append("")  # Keep one blank line
            prev_empty = True
        else:
            # Collapse multiple spaces within line
            line = " ".join(line.split())
            result_lines.append(line)
            prev_empty = False

    # Join and strip
    result = "\n".join(result_lines).strip()

    return result
