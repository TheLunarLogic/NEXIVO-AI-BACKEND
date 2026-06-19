"""PDF extraction, validation, and chunking service."""

from __future__ import annotations

import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.core.logging import logger


async def validate_typed_pdf(file_bytes: bytes) -> str:
    """Validate that *file_bytes* is a digitally-typed PDF (not scanned/handwritten).

    Returns the extracted text if valid; raises ``ValueError`` otherwise.
    """
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Could not open the file as a PDF: {exc}") from exc

    full_text = ""
    for page in doc:
        full_text += page.get_text()

    doc.close()

    stripped = full_text.strip()
    if len(stripped) < settings.MIN_PDF_TEXT_LENGTH:
        raise ValueError(
            "Only digitally typed PDFs are supported. "
            "Handwritten/scanned PDFs are not allowed."
        )

    logger.info("PDF validated — extracted %d characters", len(stripped))
    return stripped


async def extract_text(file_bytes: bytes) -> str:
    """Extract all text from a PDF file."""
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text.strip()


def chunk_text(text: str) -> list[str]:
    """Split *text* into overlapping chunks using LangChain's splitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    logger.info("Text split into %d chunks (size=%d, overlap=%d)",
                len(chunks), settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
    return chunks


def clean_text(text: str) -> str:
    """Basic cleaning: collapse whitespace, strip stray control chars."""
    import re
    text = re.sub(r"[^\S\n]+", " ", text)   # collapse spaces/tabs but keep newlines
    text = re.sub(r"\n{3,}", "\n\n", text)   # max two consecutive newlines
    return text.strip()
