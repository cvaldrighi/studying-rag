#!/usr/bin/env python3
"""
End-to-end RAG pipeline: ask a question and get a grounded answer.

Usage:
    python scripts/ask.py "Qual é o prazo de entrega do projeto?"
    python scripts/ask.py "Quais são os requisitos para participar?"
"""

import sys
from pathlib import Path

# Add project root to Python path so we can run this script from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings import Embedder
from src.llm import LLMGenerator
from src.retrieval import Reranker, Retriever, SparseRetriever
from src.storage import VectorStore


def main() -> None:
    if len(sys.argv) < 2:
        print('Uso: python scripts/ask.py "Sua pergunta aqui"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])

    # --- Setup (same as indexing, but reuse existing data) ---
    print("Carregando modelos...")
    embedder = Embedder()
    store = VectorStore("data/chroma_db")

    if store.count() == 0:
        print("❌ Nenhum documento indexado. Rode a indexação primeiro.")
        sys.exit(1)

    reranker = Reranker()
    sparse = SparseRetriever(store)
    llm = LLMGenerator(model="mistral")
    retriever = Retriever(
        embedder,
        store,
        top_k=5,
        reranker=reranker,
        sparse_retriever=sparse,
        query_rewriter=llm.rewrite_query,
    )

    # --- Retrieval ---
    print(f'🔍 Buscando: "{question}"')
    ctx = retriever.retrieve(question)

    if not ctx.has_relevant_content:
        print("❌ Não encontrei informações relevantes sobre isso nos documentos.")
        if ctx.results:
            print(f"   (melhor score de similaridade: {ctx.results[0].score:.3f})")
        return

    print(f"   {len(ctx.results)} trechos relevantes encontrados\n")

    # --- Generation ---
    print("Gerando resposta...")
    try:
        result = llm.generate(question=question, context=ctx.formatted_text)
    except ConnectionError:
        print("\n⚠️  Ollama não está rodando.")
        print("   Instale: brew install ollama")
        print("   Depois:  ollama pull mistral")
        print(f"\n--- Contexto recuperado (sem LLM, {len(ctx.results)} trechos) ---")
        print(ctx.formatted_text[:1500])
        return

    # --- Output ---
    print(f"\n{'=' * 60}")
    print(f"📖 RESPOSTA (modelo: {result.model})")
    print(f"{'=' * 60}")
    print(result.answer)
    print(f"{'=' * 60}")
    if result.prompt_tokens:
        print(f"Tokens: {result.prompt_tokens} prompt + {result.completion_tokens} resposta")

    # --- Sources ---
    print("\n📎 Fontes:")
    for r in ctx.results:
        print(f"   {r.chunk.document_name} • página {r.chunk.page_number} (score: {r.score:.3f})")


if __name__ == "__main__":
    main()
