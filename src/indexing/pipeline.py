"""
Shared indexing pipeline for PDF documents.

Extracted from main.py and scripts/index.py to avoid duplication.
Both entry points use the same extraction → chunking → embedding → storage flow.
"""

from __future__ import annotations

from pathlib import Path

from src.chunking import Chunk, RecursiveTextSplitter
from src.embeddings import Embedder
from src.extraction import PDFExtractor
from src.storage import VectorStore


def index_document(
    pdf_path: str | Path,
    store: VectorStore,
    embedder: Embedder | None = None,
    splitter: RecursiveTextSplitter | None = None,
    *,
    force: bool = False,
    verbose: bool = True,
) -> list[Chunk]:
    """
    Run the full indexing pipeline on a single PDF.

    Steps:
      1. Extract text from PDF
      2. Split into overlapping chunks
      3. Generate embeddings
      4. Store in vector database (removing old chunks if re-indexing)

    Args:
        pdf_path: Path to the PDF file.
        store: Vector store instance (persistent).
        embedder: Embedder instance. Created automatically if not provided.
        splitter: Text splitter instance. Created with defaults if not provided.
        force: If True, remove existing chunks for this document before adding.
        verbose: If True, print progress messages.

    Returns:
        The list of Chunk objects that were stored.

    Usage:
        store = VectorStore("data/chroma_db")
        chunks = index_document("data/pdfs/documento.pdf", store)
    """
    pdf_path = Path(pdf_path)

    if embedder is None:
        embedder = Embedder()
    if splitter is None:
        splitter = RecursiveTextSplitter(chunk_size=1000, chunk_overlap=200)

    # Step 1: Extract
    if verbose:
        print("  ⏳ Extraindo texto...")
    extractor = PDFExtractor()
    doc = extractor.extract(str(pdf_path))
    if verbose:
        print(f"     {doc.total_pages} páginas, {len(doc.full_text):,} caracteres")

    # Fail loudly instead of silently indexing an empty document
    if not doc.full_text.strip():
        raise ValueError(
            f"Nenhum texto extraído de '{pdf_path.name}'. "
            "O PDF provavelmente contém só imagens das páginas (escaneado), "
            "sem camada de texto. Seria preciso OCR para indexá-lo."
        )

    # Step 2: Chunk
    if verbose:
        print("  ⏳ Dividindo em chunks...")
    chunks = splitter.split(doc)
    if verbose:
        print(f"     {len(chunks)} chunks gerados")

    # Step 3: Embed
    if verbose:
        print("  ⏳ Gerando embeddings...")
    texts = [c.text for c in chunks]
    embeddings = embedder.embed_texts(texts)

    # Step 4: Store
    if verbose:
        print("  ⏳ Salvando no vector store...")
    if force:
        removed = store.remove_by_document(pdf_path.name)
        if verbose and removed > 0:
            print(f"     {removed} chunks antigos removidos")

    store.add_chunks(chunks, embeddings)
    if verbose:
        print(f"     ✓ {store.count()} chunks totais no vector store")

    return chunks
