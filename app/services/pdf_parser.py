"""
PDF text extraction service.
Uses pdfplumber as the primary extractor (better table/layout handling)
with PyPDF2 as a fallback.
"""

import io
from typing import Optional

from app.utils.logger import get_logger
from app.utils.retry import async_retry

logger = get_logger(__name__)


async def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """
    Extract plain text from a PDF byte stream.

    Attempts pdfplumber first; falls back to PyPDF2 if pdfplumber fails
    or returns empty text.

    Args:
        pdf_bytes: Raw bytes of the PDF file.

    Returns:
        Extracted plain text string.

    Raises:
        ValueError: If no text could be extracted by either method.
    """
    text = await _extract_with_pdfplumber(pdf_bytes)

    if not text or len(text.strip()) < 50:
        logger.warning("pdfplumber returned sparse text — falling back to PyPDF2")
        text = await _extract_with_pypdf2(pdf_bytes)

    if not text or len(text.strip()) < 10:
        raise ValueError(
            "Could not extract meaningful text from the PDF. "
            "The file may be scanned/image-based or corrupt."
        )

    logger.info(f"PDF extraction complete. Characters extracted: {len(text)}")
    return text.strip()


async def _extract_with_pdfplumber(pdf_bytes: bytes) -> str:
    """Use pdfplumber to extract text with layout awareness."""
    try:
        import pdfplumber

        text_parts: list[str] = []
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text(x_tolerance=2, y_tolerance=2)
                if page_text:
                    text_parts.append(page_text)
                    logger.debug(
                        f"pdfplumber: extracted {len(page_text)} chars from page {page_num}"
                    )

        return "\n".join(text_parts)

    except ImportError:
        logger.warning("pdfplumber not installed — skipping")
        return ""
    except Exception as exc:
        logger.error(f"pdfplumber extraction failed: {exc}")
        return ""


async def _extract_with_pypdf2(pdf_bytes: bytes) -> str:
    """Use PyPDF2 as fallback text extractor."""
    try:
        import PyPDF2

        reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
        text_parts: list[str] = []
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text:
                text_parts.append(page_text)
                logger.debug(
                    f"PyPDF2: extracted {len(page_text)} chars from page {page_num}"
                )

        return "\n".join(text_parts)

    except ImportError:
        logger.error("PyPDF2 not installed. Install it: pip install PyPDF2")
        return ""
    except Exception as exc:
        logger.error(f"PyPDF2 extraction failed: {exc}")
        return ""
