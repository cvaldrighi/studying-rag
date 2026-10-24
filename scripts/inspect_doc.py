#!/usr/bin/env python3
"""
Diagnóstico: mostra todos os chunks de um documento com tokens e scores.

Para cada chunk exibe:
  - página e número de tokens (marca quando passa do limite do embedder)
  - score denso (similaridade de cosseno com a pergunta)
  - score do reranker (cross-encoder)
  - o texto do chunk como ele foi armazenado

Uso:
    python scripts/inspect_doc.py "pergunta" documento.pdf
    python scripts/inspect_doc.py "pergunta" documento.pdf --full   # texto completo
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings import Embedder
from src.retrieval import Reranker
from src.storage import VectorStore

PREVIEW_CHARS = 400


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    full = "--full" in sys.argv

    if len(args) < 2:
        print('Uso: python scripts/inspect_doc.py "pergunta" documento.pdf [--full]')
        sys.exit(1)

    question, doc_name = args[0], args[1]

    store = VectorStore("data/chroma_db")
    docs = [d for d in store.get_all_documents() if d[2].get("document") == doc_name]

    if not docs:
        names = sorted({d[2].get("document") for d in store.get_all_documents()})
        print(f"❌ Documento '{doc_name}' não encontrado. Disponíveis: {names}")
        sys.exit(1)

    docs.sort(key=lambda d: int(d[0].rsplit("_", 1)[-1]))  # ordem original dos chunks

    embedder = Embedder()
    reranker = Reranker()
    max_tokens = embedder._model.max_seq_length

    texts = [text for _, text, _ in docs]
    # Vetores normalizados: produto escalar == similaridade de cosseno
    dense_scores = embedder.embed_texts(texts) @ embedder.embed_query(question)
    rerank_scores = reranker._model.predict([(question, t) for t in texts])

    print(f'\nPergunta: "{question}"')
    print(f"{len(docs)} chunks em {doc_name} (limite do embedder: {max_tokens} tokens)\n")

    for (chunk_id, text, meta), dense, rerank in zip(docs, dense_scores, rerank_scores):
        tokens = len(embedder._model.tokenizer.encode(text))
        cut = (
            f"  ⚠️  TRUNCADO ({tokens - max_tokens} tokens ignorados)" if tokens > max_tokens else ""
        )
        print("=" * 80)
        print(f"{chunk_id} | pág {meta['page']} | {len(text)} chars | {tokens} tokens{cut}")
        print(f"dense={dense:.3f} | rerank={rerank:.4f}")
        print("-" * 80)
        shown = text if full else text[:PREVIEW_CHARS] + ("…" if len(text) > PREVIEW_CHARS else "")
        print(shown)
        print()


if __name__ == "__main__":
    main()
