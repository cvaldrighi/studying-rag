"""
Testes do RecursiveTextSplitter.

O texto de teste é feito de palavras únicas ("w0000", "w0001", ...) separadas
por espaços, quebras de linha e parágrafos. Assim, qualquer palavra que apareça
num chunk e não exista no vocabulário original indica um defeito:
  - "w0007w0008" → duas palavras grudadas na emenda entre pedaços
  - "007"        → overlap que começou no meio de uma palavra
"""

from src.chunking import RecursiveTextSplitter
from src.extraction import Document, Page


def make_document(text: str) -> Document:
    return Document(
        filepath="teste.pdf",
        title="teste",
        total_pages=1,
        pages=[Page(number=1, text=text)],
        full_text=text,
    )


def build_text(paragraphs: int = 30, lines: int = 4, words: int = 8) -> tuple[str, set[str]]:
    vocabulary: list[str] = []
    paragraph_texts: list[str] = []
    for _ in range(paragraphs):
        line_texts = []
        for _ in range(lines):
            line = [f"w{len(vocabulary) + i:04d}" for i in range(words)]
            vocabulary.extend(line)
            line_texts.append(" ".join(line))
        paragraph_texts.append("\n".join(line_texts))
    return "\n\n".join(paragraph_texts), set(vocabulary)


SPLITTER = RecursiveTextSplitter(chunk_size=300, chunk_overlap=60)
TEXT, VOCABULARY = build_text()
CHUNKS = SPLITTER.split(make_document(TEXT))


def test_generates_multiple_chunks():
    assert len(CHUNKS) > 5


def test_no_glued_or_cut_words():
    for chunk in CHUNKS:
        invalid = [w for w in chunk.text.split() if w not in VOCABULARY]
        assert not invalid, f"chunk {chunk.chunk_index} tem palavras inválidas: {invalid[:5]}"


def test_consecutive_chunks_overlap():
    for previous, current in zip(CHUNKS, CHUNKS[1:]):
        first_word = current.text.split()[0]
        assert first_word in previous.text.split(), (
            f"chunk {current.chunk_index} não começa com texto do chunk anterior"
        )


def test_chunk_size_is_bounded():
    limit = SPLITTER.chunk_size + SPLITTER.chunk_overlap
    for chunk in CHUNKS:
        assert len(chunk.text) <= limit


def test_all_words_are_preserved():
    seen = {w for chunk in CHUNKS for w in chunk.text.split()}
    assert VOCABULARY <= seen
