"""
Testes do filtro de resultados do reranker (Retriever._filter_by_score_gap).

Regras:
  - nunca devolve menos que MIN_RESULTS por causa do piso absoluto
  - corta no "joelho" da curva quando há uma queda brusca de score
  - não corta quando os scores caem de forma gradual
"""

from src.chunking import Chunk
from src.retrieval import Retriever
from src.storage import SearchResult

MIN = Retriever.MIN_RESULTS


def results(*scores: float) -> list[SearchResult]:
    return [
        SearchResult(
            chunk=Chunk(f"texto {i}", "doc.pdf", 1, i, 0, 0),
            score=score,
            chunk_id=f"doc.pdf_{i}",
        )
        for i, score in enumerate(scores)
    ]


def filter_(items: list[SearchResult]) -> list[SearchResult]:
    return Retriever._filter_by_score_gap(items, min_keep=MIN)


def test_low_scores_still_return_minimum():
    # Caso real do currículo: o chunk certo recebeu 0.0001 do reranker
    filtered = filter_(results(0.0004, 0.0002, 0.0001, 0.0000, 0.0000))
    assert len(filtered) == MIN
    assert [r.chunk_id for r in filtered] == ["doc.pdf_0", "doc.pdf_1", "doc.pdf_2"]


def test_cuts_at_sharp_drop():
    filtered = filter_(results(0.95, 0.90, 0.85, 0.80, 0.05))
    assert len(filtered) == 4


def test_keeps_all_on_gradual_decline():
    filtered = filter_(results(0.9, 0.8, 0.7, 0.6, 0.5))
    assert len(filtered) == 5


def test_never_cuts_below_minimum_even_with_drop():
    filtered = filter_(results(0.95, 0.01, 0.009, 0.008, 0.007))
    assert len(filtered) == MIN


def test_fewer_results_than_minimum():
    assert len(filter_(results(0.5, 0.4))) == 2
