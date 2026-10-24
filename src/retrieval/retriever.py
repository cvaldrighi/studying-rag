"""
Semantic retriever — the "R" in RAG.

Orchestrates embedding → similarity search → (optional hybrid fusion) →
(optional reranking) → filtering → context formatting.

Supports three retrieval modes:
  - Direct:   bi-encoder only (fast)
  - Reranked: bi-encoder → cross-encoder (precise)
  - Hybrid:   bi-encoder + TF-IDF → RRF fusion → cross-encoder (most comprehensive)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.embeddings import Embedder
from src.storage import SearchResult, VectorStore

if TYPE_CHECKING:
    from src.retrieval.sparse_retriever import SparseRetriever


@dataclass
class RetrievalContext:
    """
    Structured context ready to be injected into an LLM prompt.

    Attributes:
        results: Search results with scores and metadata.
        formatted_text: Pre-formatted string ready for prompt insertion.
        has_relevant_content: Whether any result passed the relevance threshold.
    """

    results: list[SearchResult]
    formatted_text: str
    has_relevant_content: bool


class Retriever:
    """
    Retrieves relevant document chunks for a given question.

    Wraps the embedder + vector store into a single interface.
    Supports optional sparse (keyword) retrieval + cross-encoder reranking.

    Retrieval modes (auto-selected based on configuration):
      - Direct:   bi-encoder → top_k
      - Reranked: bi-encoder → cross-encoder → top_k
      - Hybrid:   bi-encoder + TF-IDF → RRF fusion → cross-encoder → top_k

    Usage:
        # Basic
        retriever = Retriever(embedder, vector_store)

        # With reranker
        retriever = Retriever(embedder, store, reranker=reranker)

        # With hybrid search (recommended for production)
        retriever = Retriever(embedder, store, reranker=reranker, sparse=sparse)
    """

    # -- Thresholds --
    BI_ENCODER_MIN_SCORE = 0.25
    FETCH_MULTIPLIER = 6  # Extra candidates for reranker pool

    # -- RRF (Reciprocal Rank Fusion) --
    RRF_K = 60  # Constant that prevents top-1 results from dominating
    # When a chunk appears in only one ranking, assign this default rank
    # in the missing ranking. Using the midpoint avoids penalizing chunks
    # that are strong in one retrieval mode but invisible to the other.
    RRF_DEFAULT_RANK = 20
    SCORE_DROP_FACTOR = 5.0  # Gap that triggers a cut (higher = more permissive)
    CROSS_ENCODER_FLOOR = 0.001  # Near-zero: BGE reranker outputs small positive scores
    # Never send fewer chunks than this to the LLM (when available). Cross-encoder
    # scores are not calibrated across question types: a near-zero score can still
    # be the best match (e.g. telegraphic text like résumés). Dropping everything
    # below the floor made the system answer "not found" for information that was
    # in the document. With a minimum, the LLM decides — the prompt tells it to say
    # when the context doesn't contain the answer.
    MIN_RESULTS = 3

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        top_k: int = 5,
        reranker=None,
        sparse_retriever: SparseRetriever | None = None,
        query_rewriter: "callable[[str], str] | None" = None,
    ) -> None:
        self._embedder = embedder
        self._store = vector_store
        self._top_k = top_k
        self._reranker = reranker
        self._sparse = sparse_retriever
        self._rewrite = query_rewriter

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(self, question: str, debug: bool = False) -> RetrievalContext:
        """Select and execute the best retrieval strategy."""
        # Query rewriting: expand short/vague questions into keyword-rich
        # search queries. The original question is still used for the
        # cross-encoder and LLM — rewriting only affects Stage 1 retrieval.
        search_query = question
        if self._rewrite is not None:
            try:
                rewritten = self._rewrite(question)
                if rewritten and rewritten != question:
                    search_query = rewritten
                    if debug:
                        print(f'  [debug] query rewritten: "{question}" → "{rewritten}"')
            except Exception:
                pass  # If rewriting fails, fall back to original question

        if self._sparse is not None:
            return self._retrieve_hybrid(question, search_query, debug=debug)
        elif self._reranker is not None:
            return self._retrieve_with_rerank(question, search_query, debug=debug)
        else:
            return self._retrieve_direct(search_query, debug=debug)

    # ------------------------------------------------------------------
    # Direct (bi-encoder only)
    # ------------------------------------------------------------------

    def _retrieve_direct(self, question: str, debug: bool = False) -> RetrievalContext:
        query_embedding = self._embedder.embed_query(question)
        raw_results = self._store.query(query_embedding, top_k=self._top_k)
        relevant = [r for r in raw_results if r.score >= self.BI_ENCODER_MIN_SCORE]

        if debug:
            scores = [f"{r.score:.3f}" for r in raw_results]
            print(
                f"  [debug] dense → {len(raw_results)} resultados → "
                f"filtro min={self.BI_ENCODER_MIN_SCORE} → "
                f"{len(relevant)} relevantes (scores: {scores})"
            )

        return RetrievalContext(
            results=relevant,
            formatted_text=self._format_context(relevant),
            has_relevant_content=len(relevant) > 0,
        )

    # ------------------------------------------------------------------
    # Reranked (bi-encoder + cross-encoder)
    # ------------------------------------------------------------------

    def _retrieve_with_rerank(
        self, question: str, search_query: str = "", debug: bool = False
    ) -> RetrievalContext:
        if not search_query:
            search_query = question

        fetch_count = self._top_k * self.FETCH_MULTIPLIER
        query_embedding = self._embedder.embed_query(search_query)
        candidates = self._store.query(query_embedding, top_k=fetch_count)

        candidates = [c for c in candidates if c.score >= self.BI_ENCODER_MIN_SCORE]

        if debug:
            print(
                f"  [debug] dense → {fetch_count} buscados → "
                f"{len(candidates)} passaram filtro min={self.BI_ENCODER_MIN_SCORE}"
            )

        if not candidates:
            return RetrievalContext(results=[], formatted_text="", has_relevant_content=False)

        # Cross-encoder always uses the original question, not the rewritten query
        reranked = self._reranker.rerank(question, candidates, top_k=self._top_k)

        if debug:
            scores = [f"{r.score:.3f}" for r in reranked]
            print(
                f"  [debug] cross-encoder → rerankeou {len(candidates)} → "
                f"top {len(reranked)} scores: {scores}"
            )

        relevant = self._filter_by_score_gap(reranked, min_keep=self.MIN_RESULTS)

        if debug:
            print(
                f"  [debug] score-gap → {len(relevant)} finais "
                f"(gap max={self.SCORE_DROP_FACTOR}x, floor={self.CROSS_ENCODER_FLOOR})"
            )

        return RetrievalContext(
            results=relevant,
            formatted_text=self._format_context(relevant),
            has_relevant_content=len(relevant) > 0,
        )

    # ------------------------------------------------------------------
    # Hybrid (dense + sparse → RRF → cross-encoder)
    # ------------------------------------------------------------------

    def _retrieve_hybrid(
        self, question: str, search_query: str = "", debug: bool = False
    ) -> RetrievalContext:
        """
        Three-stage hybrid retrieval.

        Uses search_query (potentially rewritten) for Stage 1 dense+sparse,
        and the original question for Stage 3 cross-encoder reranking.

        Stage 1 — Parallel dense + sparse search
        Stage 2 — RRF fusion
        Stage 3 — Cross-encoder reranking (if available)
        """
        if not search_query:
            search_query = question

        fetch_count = self._top_k * self.FETCH_MULTIPLIER * 2  # 50 for top_k=5

        # Stage 1: parallel retrieval (uses rewritten query for better recall)
        query_embedding = self._embedder.embed_query(search_query)
        dense_results = self._store.query(query_embedding, top_k=fetch_count)
        sparse_results = self._sparse.search(search_query, top_k=fetch_count)

        if debug:
            print(f"  [debug] stage 1 — dense: {len(dense_results)}, sparse: {len(sparse_results)}")

        # Build rank maps: chunk_id → rank (1 = best)
        dense_rank = {r.chunk_id: i + 1 for i, r in enumerate(dense_results)}
        sparse_rank = {chunk_id: i + 1 for i, (chunk_id, _score) in enumerate(sparse_results)}

        # Stage 2: RRF — score each unique chunk from both result sets
        all_chunk_ids = set(dense_rank.keys()) | set(sparse_rank.keys())

        # How many appear in only one ranking?
        dense_only = len(dense_rank.keys() - sparse_rank.keys())
        sparse_only = len(sparse_rank.keys() - dense_rank.keys())
        both = len(dense_rank.keys() & sparse_rank.keys())

        if debug:
            print(
                f"  [debug] stage 2 — RRF: {len(all_chunk_ids)} chunks únicos "
                f"(dense-only={dense_only}, sparse-only={sparse_only}, both={both})"
            )

        # Build lookup: chunk_id → SearchResult from dense results
        chunk_lookup: dict[str, SearchResult] = {}
        for r in dense_results:
            chunk_lookup[r.chunk_id] = r

        rrf_scores: list[tuple[str, float]] = []
        for chunk_id in all_chunk_ids:
            dense_r = dense_rank.get(chunk_id, self.RRF_DEFAULT_RANK)
            sparse_r = sparse_rank.get(chunk_id, self.RRF_DEFAULT_RANK)
            rrf = 1.0 / (self.RRF_K + dense_r) + 1.0 / (self.RRF_K + sparse_r)
            rrf_scores.append((chunk_id, rrf))

        # Sort by RRF descending, take top candidates
        rrf_scores.sort(key=lambda x: x[1], reverse=True)
        top_rrf = rrf_scores[: self._top_k * self.FETCH_MULTIPLIER]

        # Collect IDs that are ONLY in sparse results (not in the dense lookup)
        missing_ids = [cid for cid, _ in top_rrf if cid not in chunk_lookup]

        # Fetch missing chunks from the store by ID
        if missing_ids:
            for msr in self._store.get_by_ids(missing_ids):
                chunk_lookup[msr.chunk_id] = msr

        # Build SearchResult objects
        fused: list[SearchResult] = []
        for chunk_id, rrf_score in top_rrf:
            if chunk_id in chunk_lookup:
                sr = chunk_lookup[chunk_id]
                fused.append(SearchResult(chunk=sr.chunk, score=rrf_score, chunk_id=chunk_id))

        if debug:
            docs = set(r.chunk.document_name for r in fused)
            rrf_top_scores = [f"{s:.4f}" for _, s in top_rrf[:5]]
            print(f"  [debug] stage 2 — RRF top-5 scores: {rrf_top_scores}")
            print(
                f"  [debug] stage 2 — fused: {len(fused)} chunks "
                f"(missing_ids resolvidos: {len(missing_ids)}, docs: {docs})"
            )

        if not fused:
            return RetrievalContext(results=[], formatted_text="", has_relevant_content=False)

        # Stage 3: cross-encoder reranking (if available)
        if self._reranker is not None:
            reranked = self._reranker.rerank(question, fused, top_k=self._top_k)

            if debug:
                scores = [f"{r.score:.3f}" for r in reranked]
                print(
                    f"  [debug] stage 3 — cross-encoder: {len(fused)} → "
                    f"top {len(reranked)} scores: {scores}"
                )

            relevant = self._filter_by_score_gap(reranked, min_keep=self.MIN_RESULTS)

            if debug:
                docs_final = set(r.chunk.document_name for r in relevant)
                print(f"  [debug] stage 3 — score-gap: {len(relevant)} finais, docs: {docs_final}")
        else:
            relevant = fused[: self._top_k]

            if debug:
                print(f"  [debug] stage 3 — sem cross-encoder, top-{self._top_k} direto")

        return RetrievalContext(
            results=relevant,
            formatted_text=self._format_context(relevant),
            has_relevant_content=len(relevant) > 0,
        )

    # ------------------------------------------------------------------
    # Score gap filter
    # ------------------------------------------------------------------

    @classmethod
    def _filter_by_score_gap(
        cls, results: list[SearchResult], min_keep: int = 2
    ) -> list[SearchResult]:
        """
        Filter results by detecting the "knee" in the score curve.

        The cross-encoder produces a ranked list. A sharp drop between
        consecutive scores indicates the boundary between relevant and
        noise. We cut at that point.

        Args:
            results: Cross-encoder ranked results (best first).
            min_keep: Never cut below this count. Must be smaller than the
                      number of results, otherwise the gap check never runs
                      (previously called with min_keep=top_k, which disabled it).
        """
        above_floor = [r for r in results if r.score > cls.CROSS_ENCODER_FLOOR]
        if len(above_floor) < min_keep:
            # Floor would leave too little context: keep the best min_keep anyway
            return results[:min_keep]
        results = above_floor
        if len(results) <= min_keep:
            return results
        # Find the first sharp drop anywhere in the list. If it happens before
        # min_keep, cut at min_keep (keeps the minimum, drops the noise after it).
        for i in range(1, len(results)):
            prev_score = results[i - 1].score
            curr_score = results[i].score
            if prev_score > 0 and curr_score > 0:
                gap = prev_score / curr_score
            elif prev_score > 0 and curr_score <= 0:
                return results[: max(i, min_keep)]
            elif prev_score <= 0 and curr_score <= 0:
                gap = abs(curr_score) / max(abs(prev_score), 1e-6)
            else:
                continue
            if gap > cls.SCORE_DROP_FACTOR:
                return results[: max(i, min_keep)]
        return results

    # ------------------------------------------------------------------
    # Context formatting
    # ------------------------------------------------------------------

    @staticmethod
    def _format_context(results: list[SearchResult]) -> str:
        if not results:
            return ""
        parts: list[str] = []
        for i, result in enumerate(results, start=1):
            doc = result.chunk.document_name
            page = result.chunk.page_number
            header = f"[Trecho {i} — {doc}, página {page}]"
            parts.append(f"{header}\n{result.chunk.text}")
        return "\n\n".join(parts)
