"""
Sparse (keyword-based) retriever using TF-IDF.

Complements the dense (embedding-based) retriever. While embeddings capture
semantic similarity ("salário" ≈ "remuneração"), TF-IDF captures exact term
matching — essential for rare words like "videolaringoscopia" that embedding
models haven't learned strong representations for.

Results are keyed by ChromaDB document ID so they can be fused with dense
results via Reciprocal Rank Fusion (RRF).
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.storage import VectorStore


class SparseRetriever:
    """
    Keyword-based retriever using TF-IDF.

    Builds an in-memory sparse index from all documents in the vector store.
    Uses character n-grams to handle Portuguese morphology (captures sub-word
    patterns like "laringoscopia" within "videolaringoscopia").

    Usage:
        sparse = SparseRetriever(vector_store)
        results = sparse.search("videolaringoscopia", top_k=10)
        # Returns list of (chunk_id, score) tuples — chunk_id matches ChromaDB IDs
    """

    def __init__(self, vector_store: VectorStore) -> None:
        self._store = vector_store
        self._chunk_ids: list[str] = []  # ChromaDB IDs, aligned with TF-IDF rows
        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix = None  # scipy sparse matrix

        self._build_index()

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        """
        Search for chunks containing the query keywords.

        Args:
            query: Search query string.
            top_k: Maximum number of results.

        Returns:
            List of (chunk_id, tfidf_score) tuples sorted by score descending.
            chunk_id matches ChromaDB document IDs (e.g. "documento.pdf_42").
        """
        if self._tfidf_matrix is None or len(self._chunk_ids) == 0:
            return []

        query_vec = self._vectorizer.transform([query])
        scores = (self._tfidf_matrix @ query_vec.T).toarray().ravel()

        # Get indices of top_k non-zero scores
        nonzero_mask = scores > 0
        if not np.any(nonzero_mask):
            return []

        nonzero_indices = np.where(nonzero_mask)[0]
        if len(nonzero_indices) <= top_k:
            top_indices = nonzero_indices[np.argsort(scores[nonzero_indices])[::-1]]
        else:
            # Partial sort for efficiency
            top_n = np.argpartition(scores[nonzero_indices], -top_k)[-top_k:]
            top_indices = nonzero_indices[top_n[np.argsort(scores[nonzero_indices][top_n])[::-1]]]

        return [(self._chunk_ids[int(idx)], float(scores[idx])) for idx in top_indices]

    @property
    def document_count(self) -> int:
        return len(self._chunk_ids)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_index(self) -> None:
        """Pull all documents from the store and build the TF-IDF matrix."""
        docs = self._store.get_all_documents()
        if not docs:
            return

        self._chunk_ids = [d[0] for d in docs]
        texts = [d[1] for d in docs]

        # Character n-grams within word boundaries (3-5 chars):
        #   "videolaringoscopia" → "vid", "ide", "deo", ..., "pia"
        # This captures partial word matches — essential for Portuguese
        # compound words and rare medical terms.
        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            max_df=0.9,
            sublinear_tf=True,
        )

        self._tfidf_matrix = self._vectorizer.fit_transform(texts)
