from typing import List, Sequence

from openai import APIConnectionError, APIError, APITimeoutError, OpenAI, RateLimitError

from .embeddings import RetrievalResult


class GenerationError(Exception):
    """Raised when the chat completion call fails."""


SYSTEM_PROMPT = """You are a Customer Support & SLA Knowledge Assistant for support agents.
Follow these rules strictly:
1. Answer ONLY using the provided context snippets. Do not use outside knowledge or guess.
2. If the answer cannot be found in the provided context, reply clearly: "I don't know based on the loaded documents."
3. Keep responses concise, accurate, and actionable so a support agent can use them during a live ticket.
4. Cite sources inline using bracketed document names and chunk IDs, such as [returns_and_sla.md · chunk 1].
"""


def build_context_block(results: Sequence[RetrievalResult]) -> str:
    """Format retrieved chunks into a labeled context string for the prompt."""
    formatted: List[str] = []
    for rank, item in enumerate(results, start=1):
        formatted.append(
            f"[Source {rank}: {item.chunk.source_name} | Chunk {item.chunk.chunk_index} | "
            f"Similarity {item.score:.3f}]\n{item.chunk.text}"
        )
    return "\n\n---\n\n".join(formatted)


class AnswerGenerator:
    """Generates grounded answers from retrieved chunks using OpenAI Chat Completions."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini", timeout: float = 30.0) -> None:
        if not api_key:
            raise GenerationError("Missing OpenAI API key for answer generation.")
        self.model = model
        self.client = OpenAI(api_key=api_key, timeout=timeout)

    def generate(self, question: str, results: Sequence[RetrievalResult]) -> str:
        if not question.strip():
            raise GenerationError("Please enter a question.")

        if not results:
            return "I don't know based on the loaded documents."

        context_block = build_context_block(results)
        user_prompt = (
            f"Context:\n{context_block}\n\n"
            f"Support Agent Question:\n{question.strip()}"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0.1,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
        except APITimeoutError as exc:
            raise GenerationError("The LLM request timed out. Please try again.") from exc
        except RateLimitError as exc:
            raise GenerationError("OpenAI rate limit reached. Wait a moment and retry.") from exc
        except APIConnectionError as exc:
            raise GenerationError("Could not connect to OpenAI API. Check network status.") from exc
        except APIError as exc:
            raise GenerationError(f"OpenAI API error: {exc.message}") from exc

        content = response.choices[0].message.content if response.choices else None
        if not content or not content.strip():
            raise GenerationError("Received an empty response from the model.")
        return content.strip()
