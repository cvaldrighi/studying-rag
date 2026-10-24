"""
Cross-encoder re-ranker for improving retrieval quality.

While the bi-encoder (embedding model) compares query and document independently,
the cross-encoder reads them TOGETHER — it sees word-level interactions between
question and answer. This makes it much more precise at the cost of speed.

Strategy: two-stage retrieval
  Stage 1 (fast):     bi-encoder retrieves ~20 candidate chunks
  Stage 2 (precise):  cross-encoder re-scores those 20 → keep top 5
"""

import numpy as np
from sentence_transformers import CrossEncoder

from src.storage import SearchResult


class Reranker:
    """
    Re-scores search results using a cross-encoder model.

    A cross-encoder processes (query, document) pairs jointly, allowing it
    to understand nuanced relationships that independent embeddings miss.
    For example, it can distinguish between "battery" (legal term) and
    "battery" (electrical component) based on surrounding context.

    Model: BAAI/bge-reranker-v2-m3 (see MODEL_NAME below)
    - Multilingual cross-encoder, scores are sigmoid probabilities (0 to 1)
    - Scores are good for ORDERING candidates, but not calibrated as absolute
      relevance: telegraphic text (résumés, lists) can score near zero even
      when it contains the answer. Use relative cuts, not fixed thresholds.

    Usage:
        reranker = Reranker()
        better_results = reranker.rerank(question, candidates)
    """

    # Model: BAAI/bge-reranker-v2-m3 (~1.5 GB on first download)
    # - Multilingual (100+ languages including Portuguese)
    # - State-of-the-art cross-encoder for retrieval
    # - Works with sentence-transformers CrossEncoder API
    #
    # Lighter alternatives for Portuguese:
    #   "mixedbread-ai/mxbai-rerank-base" (~500 MB, good multilingual support)
    MODEL_NAME = "BAAI/bge-reranker-v2-m3"

    def __init__(self) -> None:
        self._model = CrossEncoder(self.MODEL_NAME)

    def rerank(
        self, query: str, candidates: list[SearchResult], top_k: int = 5
    ) -> list[SearchResult]:
        """
        Re-score candidates using the cross-encoder and return the best ones.

        Args:
            query: The user's question.
            candidates: Search results from the first-stage (bi-encoder) retrieval.
            top_k: Number of results to return after re-ranking.

        Returns:
            Re-ranked list of SearchResult with updated (cross-encoder) scores,
            sorted best-first.
        """
        if not candidates:
            return []

        # Build (query, document) pairs for the cross-encoder
        pairs = [(query, c.chunk.text) for c in candidates]

        # Cross-encoder scores: higher = more relevant
        scores = self._model.predict(pairs)

        # If a single pair, predict returns a scalar — wrap it
        if isinstance(scores, float):
            scores = [scores]

        # Attach new scores to results and sort
        reranked: list[SearchResult] = []
        for candidate, score in zip(candidates, scores):
            reranked.append(
                SearchResult(
                    chunk=candidate.chunk,
                    score=float(score),  # Cross-encoder score replaces bi-encoder score
                    chunk_id=candidate.chunk_id,  # keep the ID for tracing/debug
                )
            )

        # Sort descending by cross-encoder score
        reranked.sort(key=lambda r: r.score, reverse=True)

        return reranked[:top_k]

    def get_relevance_scores(self, query: str, candidates: list[SearchResult]) -> np.ndarray:
        """
        Get raw cross-encoder scores for analysis/debugging.

        Useful for tuning thresholds or comparing models.
        """
        if not candidates:
            return np.array([])

        pairs = [(query, c.chunk.text) for c in candidates]
        scores = self._model.predict(pairs)
        return np.array(scores)
