# RAG Estudos — Roadmap

## ✅ Pipeline completo implementado (v0.1.0)

Todas as etapas do RAG estão funcionando de ponta a ponta:

- [x] 1. Extração de PDF (PyMuPDF)
- [x] 2. Chunking recursivo com overlap
- [x] 3. Embeddings multilíngues (sentence-transformers / MiniLM)
- [x] 4. Vector Store persistente (ChromaDB)
- [x] 5. Retrieval híbrido (dense + sparse → RRF → cross-encoder → score-gap)
- [x] 6. LLM local (Ollama + Mistral 7B)
- [x] 7. Main entry point (`main.py`) com menu interativo
- [x] 8. Suporte a múltiplos PDFs com IDs únicos e re-indexação por documento
- [x] 9. Query rewriting com LLM para expandir perguntas curtas
- [x] 10. Modo debug (`/debug` no chat) para visualizar pipeline
- [x] 11. Módulo `src/indexing/` com pipeline compartilhado entre entry points

## Entry points

| Comando | Função |
|---|---|
| `python main.py` | Menu interativo: explorar biblioteca ou importar PDF |
| `python scripts/index.py <pdf>` | Indexar um PDF via linha de comando |
| `python scripts/ask.py "pergunta"` | Pergunta única via linha de comando |

## Melhorias futuras

### Qualidade de resposta
- [ ] Testar modelos maiores/mais modernos (llama3.1, mistral-nemo, gemma2)
- [ ] Adicionar metadados na indexação (título da seção, capítulo) pra melhorar contexto
- [ ] Suporte a tabelas extraídas do PDF (PyMuPDF já suporta, falta integrar)

### Funcionalidades
- [ ] Comando `/listar` no chat mostrando documentos disponíveis e estatísticas
- [ ] Histórico de perguntas e respostas na sessão
- [ ] Suporte a follow-up questions (manter contexto da conversa)
- [ ] Exportar respostas como notas de estudo (Markdown)
- [ ] Filtrar busca por documento específico no chat

### Formatos e entrada
- [ ] Suporte a DOCX, TXT, Markdown
- [ ] Suporte a OCR (Tesseract) para PDFs escaneados

### Infraestrutura
- [ ] Testes unitários para cada módulo
- [ ] Avaliar modelo de embeddings maior (multilingual-e5-base) para melhor qualidade
- [ ] Suporte a GPU local via Ollama (já funciona se disponível, falta documentar)
- [ ] Interface web simples (Streamlit ou Gradio)
