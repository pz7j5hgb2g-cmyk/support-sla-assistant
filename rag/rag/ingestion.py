from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from typing import List

from pypdf import PdfReader


class IngestionError(Exception):
    """Raised when an uploaded or pre-loaded document cannot be parsed."""


@dataclass
class TextChunk:
    """Represents a single text chunk and its source metadata."""

    chunk_id: str
    source_name: str
    chunk_index: int
    text: str


def clean_text(raw_text: str) -> str:
    """Normalize line breaks, collapse excessive blank lines, and strip control chars."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\x09\x0A\n\x20-\x7E\u00A0-\uFFFF]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_bytes(filename: str, file_bytes: bytes) -> str:
    """Extract text from .txt, .md, or .pdf bytes."""
    if not file_bytes:
        raise IngestionError(f"'{filename}' is empty.")

    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md"}:
        for encoding in ("utf-8", "latin-1"):
            try:
                return file_bytes.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise IngestionError(f"Could not decode text from '{filename}'.")

    if suffix == ".pdf":
        try:
            reader = PdfReader(BytesIO(file_bytes))
            pages: List[str] = []
            for page_num, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    pages.append(f"[Page {page_num}]\n{page_text}")
            if not pages:
                raise IngestionError(f"No extractable text found in PDF '{filename}'.")
            return "\n\n".join(pages)
        except IngestionError:
            raise
        except Exception as exc:
            raise IngestionError(f"Failed to parse PDF '{filename}': {exc}") from exc

    raise IngestionError(
        f"Unsupported file type '{suffix or 'none'}' for '{filename}'. Use .txt, .md, or .pdf."
    )


def chunk_text(
    text: str,
    source_name: str,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> List[TextChunk]:
    """Split cleaned text into overlapping character chunks along word/line boundaries."""
    cleaned = clean_text(text)
    if not cleaned:
        raise IngestionError(f"'{source_name}' contains no readable text after cleaning.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")

    chunks: List[TextChunk] = []
    start = 0
    index = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)

        if end < length:
            split_pos = max(cleaned.rfind("\n", start, end), cleaned.rfind(" ", start, end))
            if split_pos > start + (chunk_size // 2):
                end = split_pos

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(
                TextChunk(
                    chunk_id=f"{source_name}::chunk_{index}",
                    source_name=source_name,
                    chunk_index=index,
                    text=piece,
                )
            )
            index += 1

        if end >= length:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks
