from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from .embeddings import EmbeddingIndex, RetrievalResult
from .generator import AnswerGenerator
from .ingestion import IngestionError, TextChunk, chunk_text, extract_text_from_bytes


@dataclass
class DocumentRecord:
    """Tracks a loaded document and its derived chunks."""

    name: str
    char_count: int
    chunks: List[TextChunk] = field(default_factory=list)


class DocumentStore:
    """Manages loaded documents and their text chunks."""

    def __init__(self, chunk_size: int = 700, chunk_overlap: int = 120) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.documents: Dict[str, DocumentRecord] = {}

    def add_document(self, name: str, raw_text: str) -> DocumentRecord:
        chunks = chunk_text(
            raw_text,
            source_name=name,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        record = DocumentRecord(
            name=name,
            char_count=sum(len(c.text) for c in chunks),
            chunks=chunks,
        )
        self.documents[name] = record
        return record

    def remove_document(self, name: str) -> None:
        self.documents.pop(name, None)

    def all_chunks(self) -> List[TextChunk]:
        ordered: List[TextChunk] = []
        for doc in self.documents.values():
            ordered.extend(doc.chunks)
        return ordered

    @property
    def total_chunks(self) -> int:
        return sum(len(doc.chunks) for doc in self.documents.values())


@dataclass
class QueryResponse:
    """Encapsulates the generated answer and supporting retrieved chunks."""

    answer: str
    sources: List[RetrievalResult]


class RAGPipeline:
    """Coordinates document ingestion, indexing, retrieval, and grounded generation."""

    def __init__(
        self,
        api_key: str,
        chat_model: str = "gpt-4o-mini",
        embed_model: str = "text-embedding-3-small",
        chunk_size: int = 700,
        chunk_overlap: int = 120,
        top_k: int = 4,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.top_k = top_k
        self.timeout = timeout
        self.store = DocumentStore(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.index = EmbeddingIndex(
            api_key=api_key,
            model=embed_model,
            timeout=timeout,
        )
        self.generator = AnswerGenerator(
            api_key=api_key,
            model=chat_model,
            timeout=timeout,
        )

    def ingest_bytes(self, filename: str, file_bytes: bytes) -> DocumentRecord:
        raw_text = extract_text_from_bytes(filename, file_bytes)
        record = self.store.add_document(filename, raw_text)
        self.index.rebuild_from_chunks(self.store.all_chunks())
        return record

    def load_sample_directory(self, directory: Path) -> List[str]:
        loaded: List[str] = []
        if not directory.exists() or not directory.is_dir():
            return loaded
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in {".txt", ".md", ".pdf"}:
                try:
                    self.ingest_bytes(path.name, path.read_bytes())
                    loaded.append(path.name)
                except IngestionError:
                    continue
        return loaded

    def remove_document(self, filename: str) -> None:
        self.store.remove_document(filename)
        self.index.rebuild_from_chunks(self.store.all_chunks())

    def ask(self, question: str) -> QueryResponse:
        if self.index.size == 0:
            return QueryResponse(
                answer="No documents are currently loaded. Upload or load a document first.",
                sources=[],
            )
        results = self.index.search(question, top_k=self.top_k)
        answer = self.generator.generate(question, results)
        return QueryResponse(answer=answer, sources=results)
