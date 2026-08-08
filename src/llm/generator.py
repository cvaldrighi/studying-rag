"""
LLM Generator using Ollama for local inference.

Sends retrieved context + user question to a local LLM and returns
a grounded answer. No cloud, no API keys, no internet after model download.
"""

from dataclasses import dataclass

import ollama

SYSTEM_PROMPT = """\
Você é um assistente especializado em responder perguntas com base em \
documentos fornecidos como contexto. Seu objetivo é ajudar o usuário a \
ESTUDAR — portanto, seja completo, preciso e didático.

REGRAS OBRIGATÓRIAS:

1. Use TODOS os trechos fornecidos no contexto. Não responda com base em \
apenas um trecho se houver vários disponíveis. Cada trecho pode conter \
uma parte diferente da resposta.

2. O contexto contém trechos numerados como [Trecho 1 — documento, página X]. \
CITE SEMPRE a página e o documento ao fornecer cada informação \
(ex: "Conforme página 5 do documento.pdf, ...").

3. Se a informação não estiver em NENHUM dos trechos fornecidos, diga \
EXATAMENTE: "Não encontrei essa informação no documento." Não tente \
adivinhar, deduzir ou dar respostas genéricas.

4. NUNCA invente dados, datas, valores, prazos ou requisitos. \
Se o contexto não diz, você não diz. Prefiro dizer "não consta no documento" \
do que arriscar uma informação errada.

5. Seja ESPECÍFICO. Não dê respostas circulares ou genéricas — \
se a informação está no contexto, forneça o dado exato. \
Se não está, diga que não encontrou.

6. Responda em português claro, com estrutura organizada: \
use parágrafos curtos e, quando fizer sentido, listas com bullets.

7. Se a pergunta puder ser respondida apenas PARCIALMENTE (parte da \
informação está no contexto, parte não), responda primeiro o que \
encontrou e depois diga APENAS: "O documento não especifica [o que faltou]". \
Não invente uma lista de coisas que o documento não menciona.

8. Para perguntas sobre requisitos, documentação, procedimentos ou regras: \
seja minucioso. Liste todos os itens encontrados, mesmo que pareçam óbvios."""
USER_PROMPT_TEMPLATE = """\
Abaixo estão trechos dos documentos que podem conter a resposta. \
Leia TODOS os trechos antes de responder — cada um pode ter \
uma parte diferente da informação que o usuário precisa.

=== CONTEXTO DOS DOCUMENTOS ===
{context}
=== FIM DO CONTEXTO ===

Pergunta do usuário: {question}

Instruções para a resposta:
- Sintetize as informações de TODOS os trechos relevantes.
- Cite as páginas e documentos de origem para cada afirmação.
- Se algo não estiver em nenhum trecho, diga claramente.
- Seja completo: prefiro uma resposta longa e útil do que curta e vaga."""


@dataclass
class GenerationResult:
    """The result of an LLM generation."""

    answer: str
    model: str
    # Approximate token counts reported by Ollama (not all models provide these)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMGenerator:
    """
    Generates answers using a local LLM via Ollama.

    Requires Ollama to be installed and running, with at least one model pulled.
    Install:  brew install ollama
    Pull:     ollama pull mistral

    Usage:
        llm = LLMGenerator(model="mistral")
        result = llm.generate(
            question="Qual o salário do cargo?",
            context="[Trecho 1 — Página 1] R$ 4.882,98..."
        )
        print(result.answer)
    """

    DEFAULT_MODEL = "mistral"

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        """
        Initialize the generator.

        Args:
            model: Ollama model name. Must already be pulled ('ollama pull <model>').
                   Recommended for Portuguese: mistral, llama3.1, gemma2.
        """
        self._model = model
        self._ensure_model_available()

    def generate(self, question: str, context: str) -> GenerationResult:
        """
        Generate an answer grounded in the provided context.

        Args:
            question: The user's natural language question.
            context: Formatted context from the retriever (chunks with page citations).

        Returns:
            GenerationResult with the answer text, model name, and token counts.

        Raises:
            ConnectionError: If Ollama is not running.
            ollama.ResponseError: If the model returns an error.
        """
        if not context.strip():
            return GenerationResult(
                answer="Não encontrei informações relevantes sobre isso nos documentos.",
                model=self._model,
            )

        user_prompt = USER_PROMPT_TEMPLATE.format(context=context, question=question)

        try:
            response = ollama.generate(
                model=self._model,
                prompt=user_prompt,
                system=SYSTEM_PROMPT,
                options={
                    "temperature": 0.1,  # Low temperature → factual, not creative
                    "num_predict": 1024,  # Max tokens in the answer
                },
            )
        except ConnectionError:
            raise ConnectionError(
                "Ollama não está rodando. Execute 'ollama serve' ou inicie o app Ollama."
            )

        return GenerationResult(
            answer=response["response"].strip(),
            model=self._model,
            prompt_tokens=response.get("prompt_eval_count", 0),
            completion_tokens=response.get("eval_count", 0),
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def rewrite_query(self, question: str) -> str:
        """
        Expand a short user question into a keyword-rich search query.

        This helps bridge the semantic gap between natural language
        questions (e.g. "quando é a prova") and document text
        (e.g. "27 de setembro de 2026").

        The rewritten query is used ONLY for dense/sparse retrieval.
        The original question is still used for cross-encoder reranking
        and final LLM generation.

        Returns the original question if rewriting fails.
        """
        prompt = (
            "Reescreva a pergunta abaixo como palavras-chave de busca "
            "EM PORTUGUÊS. Adicione sinônimos e termos relacionados que "
            "apareceriam em um documento técnico. NÃO invente "
            "informações — apenas expanda com palavras-chave relevantes. "
            "NÃO responda a pergunta — apenas gere os termos de busca. "
            "NÃO traduza para inglês.\n\n"
            f'Pergunta: "{question}"\n\n'
            "Termos de busca em português:"
        )
        try:
            response = ollama.generate(
                model=self._model,
                prompt=prompt,
                options={
                    "temperature": 0.0,
                    "num_predict": 60,  # Short: just the expanded query
                },
            )
            rewritten = response["response"].strip().strip('"')
            return rewritten if rewritten else question
        except Exception:
            return question  # Fall back to original question on any error

    def _ensure_model_available(self) -> None:
        """
        Check if the model exists in Ollama.

        If not, attempt to pull it automatically. A ConnectionError here
        means Ollama itself isn't installed or running.
        """
        try:
            models = ollama.list()
        except ConnectionError:
            raise ConnectionError(
                "Ollama não está instalado ou não está rodando.\n"
                "Instale:  brew install ollama\n"
                "Depois:   ollama pull mistral"
            )

        # ollama.list() returns a ListResponse object with a .models attribute
        # (list of Model objects, each with a .model attribute like "mistral:latest")
        raw_models = models.models if hasattr(models, "models") else []
        model_names = [m.model for m in raw_models]

        # Model names may include a tag (e.g. "mistral:latest")
        if not any(self._model in name for name in model_names):
            print(f"⏳ Modelo '{self._model}' não encontrado. Baixando...")
            try:
                ollama.pull(self._model)
                print(f"✓ Modelo '{self._model}' baixado com sucesso!")
            except Exception as e:
                raise RuntimeError(
                    f"Falha ao baixar o modelo '{self._model}'. "
                    f"Tente manualmente: ollama pull {self._model}\n"
                    f"Erro: {e}"
                )
