from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from openai import APIConnectionError, APIError, APITimeoutError, OpenAI, RateLimitError

from .ingestion import TextChunk


class EmbeddingError(Exception):
    """Raised when embedding generation or vector search fails."""


@dataclass
class RetrievalResult:
    """A retrieved chunk paired with its similarity score."""

    chunk: TextChunk
    score: float


class EmbeddingIndex:
    """Computes OpenAI embeddings and performs cosine similarity search."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        timeout: float = 30.0,
        batch_size: int = 64,
    ) -> None:
        if not api_key:
            raise EmbeddingError("Missing OpenAI API key for embeddings.")
        self.model = model
        self.batch_size = batch_size
        self.client = OpenAI(api_key=api_key, timeout=timeout)
        self.chunks: List[TextChunk] = []
        self._matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)

    @property
    def size(self) -> int:
        return len(self.chunks)

    def clear(self) -> None:
        self.chunks = []
        self._matrix = np.empty((0, 0), dtype=np.float32)

    def _embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        vectors: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = list(texts[i : i + self.batch_size])
            try:
                response = self.client.embeddings.create(model=self.model, input=batch)
            except APITimeoutError as exc:
                raise EmbeddingError("Embedding request timed out. Please try again.") from exc
            except RateLimitError as exc:
                raise EmbeddingError("OpenAI rate limit reached while embedding documents.") from exc
            except APIConnectionError as exc:
                raise EmbeddingError("Network error while connecting to OpenAI embeddings API.") from exc
            except APIError as exc:
                raise EmbeddingError(f"OpenAI embeddings API error: {exc.message}") from exc

            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend(item.embedding for item in ordered)

        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms

    def add_chunks(self, new_chunks: Sequence[TextChunk]) -> None:
        """Embed new chunks and append them to the normalized vector index."""
        if not new_chunks:
            return
        new_vecs = self._embed_texts([c.text for c in new_chunks])
        self.chunks.extend(new_chunks)
        if self._matrix.size == 0:
            self._matrix = new_vecs
        else:
            self._matrix = np.vstack([self._matrix, new_vecs])

    def rebuild_from_chunks(self, all_chunks: Sequence[TextChunk]) -> None:
        """Rebuild the index from scratch for the active document set."""
        self.clear()
        self.add_chunks(all_chunks)

    def search(self, query: str, top_k: int = 4) -> List[RetrievalResult]:
        """Return top-k chunks ranked by cosine similarity."""
        if not query.strip() or self._matrix.size == 0 or not self.chunks:
            return []

        query_vec = self._embed_texts([query.strip()])[0]
        scores = self._matrix @ query_vec
        k = min(max(top_k, 1), len(self.chunks))
        top_indices = np.argsort(-scores)[:k]

        return [
            RetrievalResult(chunk=self.chunks[int(idx)], score=float(scores[int(idx)]))
            for idx in top_indices
        ]
