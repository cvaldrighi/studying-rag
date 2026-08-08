"""
Embedding generator using sentence-transformers.

Converts text into dense vector representations (embeddings) that capture
semantic meaning. Texts with similar meanings produce vectors that are close
together in the vector space, enabling semantic search.
"""

import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    """
    Generates embeddings for text using a multilingual model.

    The model is downloaded on first use and cached locally (~118 MB).
    All embeddings are L2-normalized so that cosine similarity simplifies
    to a dot product between vectors.

    Model: paraphrase-multilingual-MiniLM-L12-v2
    - 384-dimensional embeddings
    - 50+ languages including Portuguese
    - Runs on CPU (no GPU required)

    Usage:
        embedder = Embedder()
        vectors = embedder.embed_texts(["texto um", "texto dois"])
        query_vec = embedder.embed_query("pergunta do usuário")
    """

    MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self) -> None:
        # The SentenceTransformer constructor handles:
        #   - Downloading the model on first run (~118 MB)
        #   - Caching it for subsequent runs
        #   - Selecting the best available device (CPU/GPU)
        self._model = SentenceTransformer(self.MODEL_NAME)

    @property
    def dimension(self) -> int:
        """Number of dimensions in each embedding vector (384 for this model)."""
        return self._model.get_embedding_dimension()

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts (batch mode).

        Args:
            texts: List of text strings to embed.

        Returns:
            NumPy array of shape (len(texts), 384) with normalized vectors.
        """
        if not texts:
            return np.array([])

        # encode() handles batching internally for efficiency
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,  # L2 normalization → length 1
            show_progress_bar=False,
        )
        return np.array(embeddings)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate a single embedding for a search query.

        This is a convenience wrapper around embed_texts for the common
        case of embedding just one question.

        Args:
            query: The user's search question.

        Returns:
            NumPy array of shape (384,) with normalized vector.
        """
        result = self.embed_texts([query])
        return result[0]
