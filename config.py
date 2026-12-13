from dataclasses import dataclass
import os
from typing import Optional


@dataclass(frozen=True)
class AppConfig:
    """Configuration values loaded from environment variables or Streamlit secrets."""

    openai_api_key: Optional[str]
    chat_model: str = "gpt-4o-mini"
    embed_model: str = "text-embedding-3-small"
    chunk_size: int = 700
    chunk_overlap: int = 120
    top_k: int = 4
    request_timeout: float = 30.0


def load_config(secret_key_fallback: Optional[str] = None) -> AppConfig:
    """Load configuration cleanly without hardcoding secrets."""
    api_key = os.getenv("OPENAI_API_KEY") or secret_key_fallback
    if api_key:
        api_key = api_key.strip()

    chat_model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip()
    embed_model = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small").strip()

    return AppConfig(
        openai_api_key=api_key or None,
        chat_model=chat_model or "gpt-4o-mini",
        embed_model=embed_model or "text-embedding-3-small",
    )
