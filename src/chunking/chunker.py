"""
Recursive Text Splitter for RAG chunking.

Splits long documents into overlapping chunks, trying to break at natural
boundaries (paragraphs → sentences → words) before resorting to character-level
splits. This preserves semantic coherence within each chunk.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from src.extraction import Document


@dataclass
class Chunk:
    """A single chunk of text ready for embedding."""

    text: str
    document_name: str  # filename (e.g. "documento.pdf") — for unique IDs
    page_number: int  # 1-based — which PDF page this chunk came from
    chunk_index: int  # 0-based — position in the overall chunk sequence
    start_char: int  # character offset in the full document text
    end_char: int  # character offset (exclusive) in the full document text


class RecursiveTextSplitter:
    """
    Splits text recursively by natural separators, then merges pieces
    into chunks of approximately `chunk_size` characters with overlap.

    The recursive strategy tries separators in order:
      1. "\\n\\n" (paragraph breaks) — best semantic boundary
      2. "\\n" (line breaks) — fallback for unusual paragraph formatting
      3. ". " (sentence breaks) — for very long paragraphs
      4. " " (word breaks) — rare, for text without punctuation
      5. "" (character-level) — absolute last resort, should almost never happen

    Parameters:
        chunk_size: Target size for each chunk in characters (default 1000).
        chunk_overlap: Number of overlapping characters between consecutive chunks (default 200).
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Ordered from most semantic to least semantic boundary
        self._separators = ["\n\n", "\n", ". ", " ", ""]

    def split(self, document: Document) -> list[Chunk]:
        """
        Split a Document into overlapping chunks.

        Args:
            document: Extracted PDF document with full_text and page metadata.

        Returns:
            List of Chunk objects, each with text and page-level metadata.
        """
        full_text = document.full_text
        doc_name = Path(document.filepath).name

        # --- Build a page offset map ---
        # Maps each character position in full_text to its source page number.
        # We built full_text as "\n".join(page_texts), so we reconstruct offsets.
        page_map = self._build_page_map(document)

        # --- Phase 1: Recursive split into pieces ≤ chunk_size ---
        pieces = self._split_recursive(full_text, self._separators)

        # --- Phase 2: Merge pieces into overlapping chunks ---
        merged_texts = self._merge_with_overlap(pieces)

        # --- Phase 3: Assign metadata to each chunk ---
        chunks: list[Chunk] = []
        position = 0  # tracks current character position in full_text

        for i, chunk_text in enumerate(merged_texts):
            # Find where this chunk starts in the full text
            start_char = full_text.find(chunk_text, position)

            # If the text isn't found (rare edge case with whitespace normalization),
            # use the current position as a best-effort guess
            if start_char == -1:
                start_char = position

            end_char = start_char + len(chunk_text)
            page_number = self._char_to_page(start_char, page_map)

            chunks.append(
                Chunk(
                    text=chunk_text,
                    document_name=doc_name,
                    page_number=page_number,
                    chunk_index=i,
                    start_char=start_char,
                    end_char=end_char,
                )
            )

            position = end_char  # move forward for next search

        return chunks

    # ------------------------------------------------------------------
    # Internal: Phase 1 — Recursive split
    # ------------------------------------------------------------------

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        """
        Recursively split text until every piece fits within chunk_size.

        At each level, we try the first separator. Pieces that are still too
        large are recursively split with the remaining separators.
        """
        # Base case: text already fits in one chunk
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        # Try the current separator
        separator = separators[0]
        remaining_separators = separators[1:]

        if separator == "":
            # Last resort: character-level split
            return self._split_by_characters(text)

        # Split by the separator and process each piece
        splits = text.split(separator)

        result: list[str] = []
        for piece in splits:
            if len(piece) <= self.chunk_size:
                # This piece fits — keep it, but re-attach the separator
                # so the merged text reads naturally
                if piece.strip():
                    result.append(piece)
            else:
                # Piece too large — recurse with the next separator
                if remaining_separators:
                    sub_pieces = self._split_recursive(piece, remaining_separators)
                    result.extend(sub_pieces)
                else:
                    # No more separators left (shouldn't reach here since ""
                    # always terminates, but safety net)
                    result.append(piece)

        return result

    def _split_by_characters(self, text: str) -> list[str]:
        """Last-resort split: cut text into chunk_size character blocks."""
        pieces: list[str] = []
        for i in range(0, len(text), self.chunk_size):
            piece = text[i : i + self.chunk_size]
            if piece.strip():
                pieces.append(piece)
        return pieces

    # ------------------------------------------------------------------
    # Internal: Phase 2 — Merge with overlap
    # ------------------------------------------------------------------

    def _merge_with_overlap(self, pieces: list[str]) -> list[str]:
        """
        Merge small pieces into chunks of approximately chunk_size,
        with overlap between consecutive chunks.

        Uses a sliding-window accumulator: keep adding pieces until the
        accumulator reaches chunk_size, then emit it as a chunk. The next
        chunk starts with text from the end of the previous one (overlap).
        """
        if not pieces:
            return []

        merged: list[str] = []
        accumulator = ""

        for piece in pieces:
            # If adding this piece would exceed chunk_size, emit the accumulator
            # and start a new one with overlap
            if accumulator and len(accumulator) + len(piece) > self.chunk_size:
                merged.append(accumulator)

                # Start new accumulator with overlap from the previous chunk.
                # The separator is required: without it the last word of the
                # overlap and the first word of the piece get glued together.
                overlap = self._overlap_tail(accumulator)
                accumulator = f"{overlap} {piece}" if overlap else piece
            else:
                # Still within size — accumulate
                if accumulator:
                    accumulator += " " + piece
                else:
                    accumulator = piece

        # Don't forget the last chunk
        if accumulator.strip():
            merged.append(accumulator)

        return merged

    def _overlap_tail(self, text: str) -> str:
        """
        Return the last ~chunk_overlap characters of text, starting at a word
        boundary so the next chunk never begins with half a word.
        """
        if self.chunk_overlap == 0:
            return ""
        if len(text) <= self.chunk_overlap:
            return text.strip()

        tail = text[-self.chunk_overlap :]
        # Drop the (possibly cut) first word: start after the first whitespace
        boundary = re.search(r"\s", tail)
        return tail[boundary.end() :].strip() if boundary else ""

    # ------------------------------------------------------------------
    # Internal: Page mapping
    # ------------------------------------------------------------------

    @staticmethod
    def _build_page_map(document: Document) -> list[tuple[int, int, int]]:
        """
        Build a list of (page_number, start_char, end_char) tuples.

        Since full_text = "\\n".join(page_texts), the join character adds
        1 extra character between pages.
        """
        page_map: list[tuple[int, int, int]] = []
        offset = 0

        for page in document.pages:
            start = offset
            end = offset + len(page.text)
            page_map.append((page.number, start, end))
            offset = end + 1  # +1 for the "\n" join character

        return page_map

    @staticmethod
    def _char_to_page(char_position: int, page_map: list[tuple[int, int, int]]) -> int:
        """
        Given a character position in full_text, return the 1-based page number.
        """
        for page_number, start, end in page_map:
            if start <= char_position < end:
                return page_number

        # If beyond the last page's end, return the last page
        return page_map[-1][0] if page_map else 1
