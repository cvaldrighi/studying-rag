"""
PDF Text Extractor using PyMuPDF (fitz).

PyMuPDF was chosen over pypdf because it handles reading order correctly
in multi-column layouts — common in reports, articles, and official documents.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf  # PyMuPDF


@dataclass
class Page:
    """Represents a single page extracted from a PDF."""

    number: int  # 1-based page number
    text: str  # Cleaned text content of the page


@dataclass
class Document:
    """Represents a fully extracted PDF document."""

    filepath: str  # Original file path
    title: str  # Document title from PDF metadata (or filename)
    total_pages: int  # Total number of pages
    pages: list[Page] = field(default_factory=list)
    full_text: str = ""  # Concatenated text of all pages


class PDFExtractor:
    """
    Extracts text from PDF files using PyMuPDF.

    Usage:
        extractor = PDFExtractor()
        doc = extractor.extract("data/pdfs/documento.pdf")
        print(doc.full_text[:500])  # first 500 characters
    """

    def extract(self, filepath: str | Path) -> Document:
        """
        Open a PDF, extract text from every page, and return a Document.

        Args:
            filepath: Path to the PDF file.

        Returns:
            Document with pages, full_text, and metadata.
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"PDF not found: {filepath}")

        doc = pymupdf.open(str(filepath))

        # --- Extract metadata ---
        metadata = doc.metadata
        title = metadata.get("title") or filepath.stem

        pages: list[Page] = []
        all_texts: list[str] = []

        for page_index in range(doc.page_count):
            mu_page = doc[page_index]

            # get_text("text") preserves reading order, handles columns
            raw_text = mu_page.get_text("text")

            # --- Basic cleanup ---
            cleaned = self._clean_text(raw_text)

            page_number = page_index + 1  # 1-based for human readability
            pages.append(Page(number=page_number, text=cleaned))
            all_texts.append(cleaned)

        doc.close()

        return Document(
            filepath=str(filepath),
            title=title,
            total_pages=len(pages),
            pages=pages,
            full_text="\n".join(all_texts),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _clean_text(self, text: str) -> str:
        """
        Apply basic cleanup rules to raw PDF text.

        Rules applied (in order):
        1. Fix hyphenated line breaks: 'admi-\\nnistração' -> 'administração'
        2. Normalize line endings to \\n
        3. Collapse multiple blank lines into at most one
        4. Strip trailing whitespace from each line
        """
        # 1. Fix hyphenation — a hyphen followed by a line break
        #    Pattern: lowercase-letter + hyphen + newline + lowercase-letter
        text = re.sub(r"([a-zà-ú])-\n([a-zà-ú])", r"\1\2", text)

        # 2. Normalize line endings (CRLF, CR -> LF)
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # 3. Collapse 3+ consecutive newlines into 2 (preserve paragraph breaks)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # 4. Strip trailing whitespace per line
        text = "\n".join(line.rstrip() for line in text.splitlines())

        return text
