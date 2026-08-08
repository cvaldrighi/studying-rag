"""
Vector Store backed by ChromaDB.

Stores document chunks and their embeddings persistently on disk,
and provides similarity search to find the most relevant chunks
for a given query embedding.
"""

from dataclasses import dataclass
from pathlib import Path

import chromadb
import numpy as np

from src.chunking import Chunk


@dataclass
class SearchResult:
    """A single result from a similarity search."""

    chunk: Chunk
    score: float  # Cosine similarity (0 to 1, higher = more relevant)
    chunk_id: str = ""  # ChromaDB document ID for matching across retrievers


class VectorStore:
    """
    Persistent vector store for document chunks.

    Uses ChromaDB under the hood — an open-source embedding database
    that stores vectors on disk and provides approximate nearest neighbor
    (ANN) search via HNSW indexing.

    Usage:
        store = VectorStore("data/chroma_db")
        store.add_chunks(chunks, embeddings)
        results = store.query(query_embedding, top_k=5)
        print(f"Stored: {store.count()} chunks")
    """

    COLLECTION_NAME = "document_chunks"

    def __init__(self, persist_directory: str | Path) -> None:
        """
        Open or create a vector store at the given directory.

        Args:
            persist_directory: Path where ChromaDB will store its data.
                               Created automatically if it doesn't exist.
        """
        self._persist_dir = str(persist_directory)

        # PersistentClient keeps data on disk between runs
        self._client = chromadb.PersistentClient(path=self._persist_dir)

        # get_or_create: reuses existing collection or creates a new one
        # The collection is like a "table" — it holds all our chunks
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # Use cosine distance for search
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """
        Insert chunks and their embeddings into the store.

        Each chunk becomes a document with:
          - id: unique identifier (chunk index)
          - document: the chunk text
          - embedding: the 384-dimensional vector
          - metadata: page number for source attribution

        Args:
            chunks: List of Chunk objects to store.
            embeddings: NumPy array of shape (len(chunks), 384).
        """
        if len(chunks) == 0:
            return

        if len(chunks) != len(embeddings):
            raise ValueError(f"Mismatch: {len(chunks)} chunks but {len(embeddings)} embeddings")

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, str | int]] = []
        vectors: list[list[float]] = []

        for i, chunk in enumerate(chunks):
            # Unique ID: document name + chunk index avoids collisions
            # between different PDFs (e.g. "doc_a.pdf_0" vs "doc_b.pdf_0")
            ids.append(f"{chunk.document_name}_{chunk.chunk_index}")
            documents.append(chunk.text)
            metadatas.append(
                {
                    "document": chunk.document_name,
                    "page": chunk.page_number,
                }
            )
            vectors.append(embeddings[i].tolist())

        self._collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=vectors,
        )

    def query(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        """
        Find the top_k chunks most similar to the query embedding.

        Args:
            query_embedding: Normalized embedding of the user's question (shape: 384,).
            top_k: Number of results to return (default 5).

        Returns:
            List of SearchResult, sorted by relevance (highest score first).
        """
        if self.count() == 0:
            return []

        raw_results = self._collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.count()),
            include=["documents", "metadatas", "distances"],
        )

        # ChromaDB returns results grouped by query; we only sent one query
        # so we unpack the first (and only) result group.
        results: list[SearchResult] = []
        ids = raw_results["ids"][0]
        documents = raw_results["documents"][0]
        metadatas = raw_results["metadatas"][0]
        distances = raw_results["distances"][0]

        for i, doc_id in enumerate(ids):
            # ID format: "document_name_chunkindex" (e.g. "documento.pdf_42")
            # Old-format IDs are just numbers like "0" — handle both.
            document_name = metadatas[i].get("document", "desconhecido")
            page_number = metadatas[i]["page"]
            distance = distances[i]

            # Extract chunk_index from the ID.
            # Format: split on last underscore → "documento.pdf_42" → 42
            # Old format: just a number as string → "42" → 42
            chunk_index = int(doc_id.rsplit("_", 1)[-1]) if "_" in doc_id else int(doc_id)

            # ChromaDB with "cosine" space returns cosine *distance* (1 - similarity).
            # We convert back to similarity for a more intuitive score.
            score = 1.0 - distance

            # Reconstruct a lightweight Chunk for the result.
            # We don't have start_char/end_char since those aren't stored,
            # but that's fine — the retriever only needs text and page.
            chunk = Chunk(
                text=documents[i],
                document_name=document_name,
                page_number=page_number,
                chunk_index=chunk_index,
                start_char=0,  # Not stored; not needed at retrieval time
                end_char=0,
            )
            results.append(SearchResult(chunk=chunk, score=score, chunk_id=doc_id))

        return results

    def count(self) -> int:
        """Return the number of chunks currently stored."""
        return self._collection.count()

    def remove_by_document(self, document_name: str) -> int:
        """
        Remove all chunks belonging to a specific document.

        Useful when re-indexing a single PDF without touching others.

        Args:
            document_name: The filename (e.g. "documento.pdf").

        Returns:
            Number of chunks removed.
        """
        before = self.count()
        self._collection.delete(where={"document": document_name})
        after = self.count()
        return before - after

    def get_by_ids(self, chunk_ids: list[str]) -> list[SearchResult]:
        """
        Fetch specific chunks by their ChromaDB IDs.

        Used by the hybrid retriever to look up chunks that were found
        by sparse (TF-IDF) search but not by dense (embedding) search.

        Args:
            chunk_ids: List of ChromaDB document IDs to fetch.

        Returns:
            List of SearchResult objects (only for IDs that exist).
        """
        if not chunk_ids or self.count() == 0:
            return []

        raw = self._collection.get(
            ids=chunk_ids,
            include=["documents", "metadatas"],
        )

        results: list[SearchResult] = []
        for i, doc_id in enumerate(raw["ids"]):
            document_name = (
                raw["metadatas"][i].get("document", "desconhecido")
                if raw["metadatas"]
                else "desconhecido"
            )
            page_number = raw["metadatas"][i]["page"] if raw["metadatas"] else 0
            chunk_index = int(doc_id.rsplit("_", 1)[-1]) if "_" in doc_id else int(doc_id)

            chunk = Chunk(
                text=raw["documents"][i] if raw["documents"] else "",
                document_name=document_name,
                page_number=page_number,
                chunk_index=chunk_index,
                start_char=0,
                end_char=0,
            )
            results.append(SearchResult(chunk=chunk, score=0.0, chunk_id=doc_id))

        return results

    def get_all_documents(self) -> list[tuple[str, str, dict]]:
        """
        Return all documents as (id, text, metadata) tuples.

        Used by SparseRetriever to build the TF-IDF index with ChromaDB IDs.
        """
        if self.count() == 0:
            return []

        raw = self._collection.get(include=["documents", "metadatas"])
        ids = raw["ids"]
        documents = raw["documents"] or []
        metadatas = raw["metadatas"] or []

        return list(zip(ids, documents, metadatas))

    def clear(self) -> None:
        """
        Delete all chunks from the store.

        Useful when re-indexing from scratch.
        """
        self._client.delete_collection(name=self.COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
