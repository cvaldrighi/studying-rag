#!/usr/bin/env python3
"""
RAG Estudos — Ferramenta interativa de estudos com PDFs.

Uso:
    python main.py

Fluxo:
    Menu principal → [1] Explorar biblioteca → chat com perguntas
                   → [2] Importar novo documento → indexar PDF
                   → [3] Sair

Comandos do chat:
    /sair   — voltar ao menu
    /debug  — ativar/desativar visualização do pipeline de retrieval
"""

import shutil
import sys
from pathlib import Path

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.embeddings import Embedder
from src.indexing import index_document
from src.llm import LLMGenerator
from src.retrieval import Reranker, Retriever, SparseRetriever
from src.storage import VectorStore

# ---------------------------------------------------------------------------
# Shared state — loaded once, reused across sessions
# ---------------------------------------------------------------------------

_embedder: Embedder | None = None
_reranker: Reranker | None = None
_store: VectorStore | None = None
_sparse: SparseRetriever | None = None
_retriever: Retriever | None = None
_llm: LLMGenerator | None = None

PDFS_DIR = Path("data/pdfs")


def _init_models(verbose: bool = True) -> None:
    """Lazy-load all models once. Called on first use."""
    global _embedder, _reranker, _store, _sparse, _retriever, _llm

    if _embedder is not None:
        return  # Already initialized

    if verbose:
        print("⚙️  Carregando modelos...")

    _embedder = Embedder()
    _reranker = Reranker()
    _store = VectorStore("data/chroma_db")
    _llm = LLMGenerator(model="mistral")  # Must init before retriever (needs rewrite_query)
    _sparse = SparseRetriever(_store)
    _retriever = Retriever(
        _embedder,
        _store,
        top_k=5,
        reranker=_reranker,
        sparse_retriever=_sparse,
        query_rewriter=_llm.rewrite_query,
    )

    if verbose:
        print(f"   ✓ {_store.count()} chunks indexados")
        print()


def _rebuild_retriever() -> None:
    """Recreate sparse index and retriever after adding a new document."""
    global _sparse, _retriever
    _sparse = SparseRetriever(_store)
    _retriever = Retriever(
        _embedder,
        _store,
        top_k=5,
        reranker=_reranker,
        sparse_retriever=_sparse,
        query_rewriter=_llm.rewrite_query,
    )


# ---------------------------------------------------------------------------
# Menus
# ---------------------------------------------------------------------------


def main_menu() -> None:
    """Main entry point — choose between exploring or importing."""
    _init_models(verbose=False)

    while True:
        # Re-count every loop iteration (imports may have added PDFs)
        pdfs_dir = Path("data/pdfs")
        pdf_count = len(list(pdfs_dir.glob("*.pdf"))) if pdfs_dir.exists() else 0
        store_count = _store.count() if _store else 0

        print()
        print("=" * 50)
        print("  📚  RAG Estudos — Sua Biblioteca de Documentos")
        print("=" * 50)

        if store_count > 0:
            print(f"  {pdf_count} documento(s) • {store_count} chunks disponíveis")
        elif pdf_count > 0:
            print(f"  {pdf_count} PDF(s) na pasta data/pdfs/ (não indexados)")
        else:
            print("  Nenhum documento encontrado. Importe um PDF para começar.")

        print()
        print("  [1] 🔍  Explorar biblioteca (fazer perguntas)")
        print("  [2] 📄  Importar novo documento")
        print("  [3] 🚪  Sair")
        print()

        choice = input("  O que você quer fazer? [1-3] ").strip()

        if choice == "1":
            _init_models()
            chat_session()
        elif choice == "2":
            import_pdf()
        elif choice == "3":
            print("\n  Até mais! Bons estudos. 📖\n")
            sys.exit(0)
        else:
            print("  ❌ Opção inválida. Escolha 1, 2 ou 3.")


# ---------------------------------------------------------------------------
# Chat session
# ---------------------------------------------------------------------------


def chat_session() -> None:
    """Interactive Q&A loop against indexed documents."""
    store_count = _store.count() if _store else 0

    if store_count == 0:
        print("\n  ❌ Nenhum documento indexado ainda.")
        print("     Volte ao menu e escolha [2] para importar um PDF.")
        input("\n  Pressione Enter para voltar...")
        return

    print()
    print("  ┌─────────────────────────────────────────────┐")
    print("  │  🔍  Modo Estudo — Tire suas dúvidas         │")
    print("  │  Digite /sair para voltar ao menu            │")
    print("  │  Digite /debug para ver o pipeline           │")
    print(f"  │  {store_count} chunks disponíveis para consulta          │")
    print("  └─────────────────────────────────────────────┘")
    print()

    debug_mode = False

    while True:
        try:
            question = input("  🎓 Sua pergunta: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n")
            break

        if not question:
            continue

        if question.lower() in ("/sair", "/quit", "/exit", "sair"):
            break

        if question.lower() == "/debug":
            debug_mode = not debug_mode
            status = "ATIVO" if debug_mode else "INATIVO"
            print(f"  🔧 Modo debug: {status}")
            print()
            continue

        # --- Retrieval ---
        ctx = _retriever.retrieve(question, debug=debug_mode)

        if not ctx.has_relevant_content:
            print()
            print("  ❌ Não encontrei informações sobre isso nos documentos.")
            print()
            continue

        # --- Generation ---
        print("  ⏳ Buscando resposta...", end="\r")
        result = _llm.generate(question=question, context=ctx.formatted_text)

        # --- Display ---
        print(" " * 30, end="\r")  # Clear the "Buscando..." message
        print()
        print(f"  📖 {result.answer}")
        print(f"     ── {len(ctx.results)} fontes • modelo: {result.model}")
        print()


# ---------------------------------------------------------------------------
# PDF import
# ---------------------------------------------------------------------------


def import_pdf() -> None:
    """Import and index a new PDF document."""
    print()
    print("  ┌─────────────────────────────────────────────┐")
    print("  │  📄  Importar novo documento                  │")
    print("  │  Cole o caminho do arquivo PDF                │")
    print("  │  ou arraste o arquivo para o terminal         │")
    print("  └─────────────────────────────────────────────┘")
    print()

    pdf_path_str = input("  Caminho do PDF: ").strip()

    if not pdf_path_str:
        print("  ❌ Nenhum caminho fornecido.")
        input("\n  Pressione Enter para voltar...")
        return

    pdf_path = Path(pdf_path_str)

    if not pdf_path.exists():
        print(f"  ❌ Arquivo não encontrado: {pdf_path}")
        input("\n  Pressione Enter para voltar...")
        return

    if not pdf_path.suffix.lower() == ".pdf":
        print("  ❌ O arquivo precisa ser um PDF.")
        input("\n  Pressione Enter para voltar...")
        return

    # Copy to data/pdfs/
    PDFS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = PDFS_DIR / pdf_path.name

    if target_path.exists():
        print(f"  ⚠️  '{target_path.name}' já existe em data/pdfs/.")
        overwrite = input("  Sobrescrever? [s/N] ").strip().lower()
        if overwrite != "s":
            print("  Importação cancelada.")
            input("\n  Pressione Enter para voltar...")
            return

    shutil.copy2(pdf_path, target_path)
    print(f"  ✓ PDF copiado para data/pdfs/{target_path.name}")

    # Ensure models are loaded
    _init_models(verbose=False)

    print()
    # Run the shared indexing pipeline (extract → chunk → embed → store)
    index_document(
        target_path,
        _store,
        embedder=_embedder,
        force=True,
        verbose=True,
    )

    # Rebuild the sparse (TF-IDF) index and retriever to include the new document
    print("  ⏳ Atualizando índice de busca lexical...")
    _rebuild_retriever()
    print(f"     ✓ {_sparse.document_count} documentos no índice lexical")

    print()
    print(f"  ✅ '{target_path.name}' importado e indexado com sucesso!")
    print()
    print("  Você já pode voltar ao menu e escolher [1] para fazer perguntas.")
    input("\n  Pressione Enter para voltar ao menu...")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main_menu()
