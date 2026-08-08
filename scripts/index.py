#!/usr/bin/env python3
"""
Index a PDF document into the vector store.

Usage:
    python scripts/index.py data/pdfs/documento.pdf
    python scripts/index.py data/pdfs/documento.pdf --force  (re-index even if already done)
"""

import shutil
import sys
from pathlib import Path

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings import Embedder
from src.indexing import index_document
from src.retrieval import SparseRetriever
from src.storage import VectorStore


def main() -> None:
    if len(sys.argv) < 2:
        print("Uso: python scripts/index.py <caminho-do-pdf> [--force]")
        print("Ex:   python scripts/index.py data/pdfs/documento.pdf")
        sys.exit(1)

    pdf_path = Path(sys.argv[1])
    force = "--force" in sys.argv

    if not pdf_path.exists():
        print(f"❌ Arquivo não encontrado: {pdf_path}")
        sys.exit(1)

    # --- Copy PDF to data/pdfs/ if it's not already there ---
    pdfs_dir = Path("data/pdfs")
    pdfs_dir.mkdir(parents=True, exist_ok=True)

    target_pdf = pdfs_dir / pdf_path.name
    if pdf_path != target_pdf:
        if target_pdf.exists() and not force:
            print(f"⚠️  '{target_pdf.name}' já existe em data/pdfs/.")
            print("   Use --force para sobrescrever.")
        else:
            shutil.copy2(pdf_path, target_pdf)
            print(f"📄 PDF copiado para data/pdfs/{target_pdf.name}")

    # --- Run the shared indexing pipeline ---
    print(f"\n📖 Processando: {target_pdf.name}")
    print("-" * 40)

    store = VectorStore("data/chroma_db")
    embedder = Embedder()

    index_document(target_pdf, store, embedder=embedder, force=force)

    # --- Rebuild sparse (TF-IDF) index so hybrid search stays consistent ---
    print("  Reconstruindo índice de busca lexical...")
    sparse = SparseRetriever(store)
    print(f"     {sparse.document_count} documentos no índice lexical")

    print("-" * 40)
    print(f"✅ '{target_pdf.name}' indexado com sucesso!")
    print("\nAgora você pode fazer perguntas:")
    print("   python main.py")
    print("   ou")
    print('   python scripts/ask.py "Sua pergunta aqui"')


if __name__ == "__main__":
    main()
