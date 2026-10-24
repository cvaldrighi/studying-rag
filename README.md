# RAG Estudos 📚

Ferramenta de estudo baseada em **RAG** (Retrieval-Augmented Generation). Tudo roda 100% local — sem API keys, sem cloud.

**Como funciona:** você importa PDFs, o sistema processa o conteúdo, e você pode fazer perguntas sobre eles. As respostas são geradas por uma LLM local com citações das páginas dos documentos.

---

## Pré-requisitos

### 1. Python 3.11+

```bash
python3 --version  # Deve mostrar 3.11 ou superior
```

### 2. Ollama (runtime de LLMs locais)

```bash
# macOS
brew install ollama

# Linux
curl -fsSL https://ollama.com/install.sh | sh

# Puxe o modelo (o código faz isso automaticamente na primeira execução,
# mas você pode adiantar):
ollama pull mistral
```

### 3. Dependências Python

```bash
python3 -m venv venv
source venv/bin/activate        # ativa o ambiente virtual
# Seu terminal deve mostrar (venv) no início da linha agora
pip install -e "."
```

---

## Como usar

> ⚠️ **Sempre ative o ambiente virtual antes de rodar qualquer comando:**
> ```bash
> source venv/bin/activate
> ```
> No macOS, o comando Python é `python3`. Com o venv ativado, `python` funciona.
> Se esquecer de ativar, use `python3` em vez de `python` nos comandos abaixo.

### Modo interativo (recomendado)

```bash
source venv/bin/activate  # ⬅️ sempre faça isso primeiro!
python main.py
```

Menu principal:
```
==================================================
  📚  RAG Estudos — Sua Biblioteca de Documentos
==================================================
  2 documento(s) • 164 chunks disponíveis

  [1] 🔍  Explorar biblioteca (fazer perguntas)
  [2] 📄  Importar novo documento
  [3] 🚪  Sair

  O que você quer fazer? [1-3]
```

- **Opção 1** — Abre o chat. Digite perguntas e receba respostas com citações.
- **Opção 2** — Importa um PDF (cole o caminho ou arraste o arquivo pro terminal).
- **Opção 3** — Sai.

#### Comandos do chat

| Comando | Função |
|---|---|
| `/debug` | Ativa/desativa visualização detalhada do pipeline de retrieval |
| `/sair`  | Volta ao menu principal |

### Linha de comando

```bash
# Indexar um PDF
python scripts/index.py data/pdfs/documento.pdf
python scripts/index.py data/pdfs/documento.pdf --force   # re-indexar

# Fazer uma pergunta (sem abrir o chat)
python scripts/ask.py "Qual o prazo de entrega do projeto?"
```

---

## Arquitetura RAG

O pipeline tem duas fases. Cada etapa é um módulo independente — nenhum sabe como o outro funciona internamente.

```
FASE 1 — INDEXAÇÃO (uma vez por documento)

  PDF → PyMuPDF extrai texto
      → RecursiveTextSplitter divide em chunks com overlap
      → MiniLM gera 384 embeddings multilíngues
      → ChromaDB armazena em disco

FASE 2 — CONSULTA (a cada pergunta)

  Pergunta → LLM expande pergunta (query rewriting)
           → Densa:   MiniLM embedda → ChromaDB top 60
           → Esparsa: TF-IDF busca lexical top 60
           → RRF funde os rankings (Reciprocal Rank Fusion)
           → BGE-reranker re-scoreia os 30 melhores (cross-encoder)
           → Score-gap filter remove ruído
           → Mistral 7B gera resposta com citações
```

### Three-stage retrieval (híbrido)

| Estágio | Modelo | Função |
|---|---|---|
| 1. Bi-encoder (denso) | `paraphrase-multilingual-MiniLM-L12-v2` | Similaridade semântica: chunks → 60 candidatos |
| 1. TF-IDF (esparso) | `TfidfVectorizer` com char n-grams (3-5) | Palavras-chave exatas: captura termos que embeddings perdem |
| 2. RRF | Reciprocal Rank Fusion (K=60) | Combina rankings denso + esparso → top 30 |
| 3. Cross-encoder | `BAAI/bge-reranker-v2-m3` | Re-ranking preciso: 30 → top 5 relevantes |

O **query rewriting** expande perguntas curtas ("quando é a prova") em buscas ricas ("data da prova, aplicação das provas, cronograma") antes do estágio 1, melhorando a recuperação de chunks que não têm sobreposição semântica direta com a pergunta.

O cross-encoder lê (pergunta + chunk) **juntos**, entendendo relações que embeddings independentes não capturam. O RRF garante que chunks encontrados por apenas um método ainda entrem na disputa.

---

## Estrutura do projeto

```
studying-rag/
├── main.py                 # Menu interativo principal
├── scripts/
│   ├── index.py            # Indexa um PDF no vector store
│   ├── ask.py              # Faz uma pergunta via linha de comando
│   ├── inspect_doc.py      # Diagnóstico: chunks, tokens e scores de um documento
│   └── check_reranker.py   # Diagnóstico: sanity check do reranker (model card)
├── tests/                  # Testes unitários (pytest)
├── data/
│   ├── pdfs/               # PDFs dos documentos (gitignored)
│   └── chroma_db/          # Vector store persistente (gitignored)
├── src/
│   ├── extraction/         # Extrai texto de PDFs (PyMuPDF)
│   ├── chunking/           # Divide texto em chunks com overlap
│   ├── embeddings/         # Gera embeddings multilíngues (MiniLM)
│   ├── storage/            # Vector store (ChromaDB)
│   ├── retrieval/          # Busca híbrida + reranking (BGE)
│   ├── llm/                # Geração de respostas + query rewriting (Ollama + Mistral)
│   └── indexing/           # Pipeline compartilhado de indexação
├── pyproject.toml          # Dependências e configuração
├── requirements.lock       # Versões exatas testadas
└── README.md
```

---

## Modelos utilizados

| Modelo | Tamanho | Função |
|---|---|---|
| `paraphrase-multilingual-MiniLM-L12-v2` | ~118 MB | Embeddings (bi-encoder, 50+ línguas) |
| `BAAI/bge-reranker-v2-m3` | ~1.5 GB | Reranking (cross-encoder multilíngue) |
| `mistral:latest` (via Ollama) | ~4.4 GB | Geração de respostas + query rewriting (7B parâmetros) |

**Total no disco:** ~6 GB (download único na primeira execução).

---

## Desenvolvimento

```bash
# Instalar com as versões exatas testadas
pip install -r requirements.lock && pip install -e ".[dev]"

# Testes
pytest

# Lint e formatação
ruff check src/ scripts/ tests/ main.py
ruff format src/ scripts/ tests/ main.py

# Diagnóstico de retrieval: ver chunks, tokens e scores de um documento
python scripts/inspect_doc.py "sua pergunta" documento.pdf [--full]

# Conferir se o reranker reproduz o resultado do model card
python scripts/check_reranker.py
```

---

## Limitações conhecidas e próximos passos

Levantadas com os scripts de diagnóstico. As correções simples já foram aplicadas;
as demais exigem reindexar ou mudam o comportamento do pipeline, então deveriam
ser validadas com uma avaliação antes (ver último item).

### Corrigido

| Problema | Impacto | Correção |
|---|---|---|
| Palavras grudadas na emenda do overlap (`PROFISSIONALSoftware`) e overlap começando no meio da palavra | Tokens inexistentes prejudicavam embeddings e TF-IDF | Separador entre overlap e próximo pedaço; overlap começa em limite de palavra (`tests/test_chunker.py`) |
| Piso absoluto do reranker (`0.001`) descartava todos os chunks | Respostas "não encontrei" com a informação no documento | Mínimo de 3 chunks sempre enviados à LLM (`MIN_RESULTS`) |
| Filtro score-gap nunca executava (`min_keep == top_k`) | Ruído chegava à LLM | Corte no primeiro "joelho" da curva, respeitando o mínimo (`tests/test_score_filter.py`) |
| `scikit-learn` usado mas não declarado; versões sem lock | Instalação não reprodutível | Dependência declarada e `requirements.lock` |
| PDF só com imagens era indexado vazio, sem aviso | Documento "sumia" da busca | Indexação falha com erro explicando o motivo |

### Em aberto

- **Embeddings truncados em 128 tokens.** O `paraphrase-multilingual-MiniLM-L12-v2`
  lê no máximo 128 tokens, mas os chunks de 1000 caracteres têm 230–300 tokens: a
  busca densa ignora até ~55% de cada chunk. Opções: chunks menores, ou um modelo
  com janela maior (ex.: `intfloat/multilingual-e5-small`, 384 dimensões e 512 tokens,
  que exige os prefixos `query:` / `passage:`). Exige reindexar.
- **Citações de página podem se deslocar em documentos longos.** O chunker localiza
  cada chunk com `full_text.find(chunk_text)`, mas o texto do chunk não é idêntico ao
  original (os separadores viram espaço), então cai numa estimativa que acumula erro
  a cada chunk. Solução: dividir página por página, herdando o número da página.
- **Estrutura perdida no chunking.** Quebras de linha e títulos de seção viram texto
  corrido.
- **Perda de contexto em documentos semiestruturados.** Num currículo, o chunk da
  experiência não diz de quem é nem que é uma lista de empregos, e o reranker zera
  perguntas como "em qual empresa ela trabalhou por último?" (0.0000), mas dá 0.20
  para "qual a experiência profissional mais recente?". Solução: prefixar cada chunk
  com título do documento e seção (*contextual retrieval*).
- **Query rewriting gera termos ruins** com o Mistral 7B (`emprego_de_carolina`) e é
  cortado pelo limite de 60 tokens. Avaliar se ajuda ou atrapalha.
- **RRF com rank padrão 20:** um chunk ausente de uma das listas fica melhor
  posicionado que os das posições 21–60 dela. No RRF clássico, ele não soma nada.
- **Cabeçalhos e rodapés repetidos** em todas as páginas poluem os chunks.
- **PDFs escaneados** precisam de OCR (Tesseract ou serviços como AWS Textract).
- **Falta uma avaliação.** Um conjunto de perguntas com o chunk esperado e métricas
  como recall@k e MRR para medir cada mudança acima antes de adotá-la.
