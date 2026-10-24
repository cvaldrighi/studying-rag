#!/usr/bin/env python3
"""
Sanity check do reranker (BAAI/bge-reranker-v2-m3).

Compara três coisas:
  1. O modelo rodando direto pelo transformers (código do model card oficial)
  2. O mesmo modelo pelo CrossEncoder do sentence-transformers (como o projeto usa)
  3. Variações de pergunta em português sobre o currículo

Referência do model card (logits brutos):
  ['what is panda?', 'hi']                 -> ~ -5.65  (sigmoid ~ 0.003)
  ['what is panda?', 'The giant panda...'] -> ~  5.26  (sigmoid ~ 0.995)

Uso:
    python scripts/check_reranker.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.retrieval import Reranker

MODEL = Reranker.MODEL_NAME

REFERENCE_PAIRS = [
    ("what is panda?", "hi"),
    (
        "what is panda?",
        "The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear or "
        "simply panda, is a bear species endemic to China.",
    ),
]

CHUNK = (
    "EXPERIÊNCIA PROFISSIONAL Software Engineer, iFood - Anota AI 05/2026 – 10/2026. "
    "Refatorei os fluxos de pagamento com cartão de crédito e Pix em microsserviços."
)
PT_PAIRS = [
    ("Em qual empresa ela trabalhou por último?", CHUNK),
    ("Em qual empresa a Carolina trabalhou por último?", CHUNK),
    ("Onde a Carolina trabalha?", CHUNK),
    ("Qual a experiência profissional mais recente?", CHUNK),
    ("Carolina trabalhou no iFood?", CHUNK),
    ("Qual a receita de bolo de cenoura?", CHUNK),  # controle negativo
]


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return 1 / (1 + torch.exp(-x))


def main() -> None:
    print(f"Modelo: {MODEL}\n")

    # 1. transformers puro (model card)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
    with torch.no_grad():
        inputs = tok(
            [list(p) for p in REFERENCE_PAIRS],
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=512,
        )
        logits = model(**inputs).logits.view(-1).float()
    print("1) transformers puro — esperado logits ~[-5.65, 5.26]")
    print(f"   logits:  {[round(v, 3) for v in logits.tolist()]}")
    print(f"   sigmoid: {[round(v, 4) for v in sigmoid(logits).tolist()]}\n")

    # 2. CrossEncoder (como o projeto usa)
    reranker = Reranker()
    st_scores = reranker._model.predict(REFERENCE_PAIRS)
    print("2) CrossEncoder (sentence-transformers) — esperado ~[0.003, 0.995]")
    print(f"   scores:  {[round(float(s), 4) for s in st_scores]}\n")

    # 3. Perguntas em português contra o trecho do currículo
    print("3) Variações em português (CrossEncoder):")
    for (q, _), s in zip(PT_PAIRS, reranker._model.predict(PT_PAIRS)):
        print(f"   {float(s):.4f}  {q}")


if __name__ == "__main__":
    main()
