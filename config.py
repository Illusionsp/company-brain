"""Application configuration.

All runtime settings are typed and loaded from environment variables or a
local ``.env`` file.  The module intentionally exposes a single ``settings``
singleton so the rest of the code base can import configuration cheaply.
"""

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings (Pydantic v2)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── AI providers — configure ONE ─────────────────────────────
    GROQ_API_KEY: Optional[str] = None       # free — console.groq.com
    GEMINI_API_KEY: Optional[str] = None     # free — aistudio.google.com
    ANTHROPIC_API_KEY: Optional[str] = None
    OPENAI_API_KEY: Optional[str] = None

    # ── Vector store (Qdrant) ────────────────────────────────────
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_COLLECTION: str = "company_brain"
    QDRANT_API_KEY: Optional[str] = None

    # ── Cache (Redis) ────────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"

    # ── Models ───────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIM: int = 384
    EMBED_BATCH_SIZE: int = 32
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANK_SCORE_THRESHOLD: float = 0.15

    # ── RAG / chunking ───────────────────────────────────────────
    INITIAL_TOP_K: int = 20
    FINAL_TOP_K: int = 4
    MAX_CHARS: int = 1200
    CHUNK_SIZE: int = 1200       # backwards-compatible alias
    CHUNK_OVERLAP: int = 150
    MAX_TOKENS: int = 1024
    TEMPERATURE: float = 0.1
    WORKSPACE_ID: str = "default"

    # ── Cache TTLs (seconds) ─────────────────────────────────────
    CACHE_EMBEDDING_TTL_SECONDS: int = 24 * 60 * 60   # 24 hours
    CACHE_RESPONSE_TTL_SECONDS: int = 60 * 60         # 1 hour

    # ── Observability ────────────────────────────────────────────
    TRACE_LOG_PATH: str = "logs/rag_traces.jsonl"
    RETRIEVAL_LATENCY_TARGET_MS: int = 200

    # ── Interfaces ───────────────────────────────────────────────
    APP_TITLE: str = "Company Brain"
    TELEGRAM_BOT_TOKEN: Optional[str] = None
    API_BASE_URL: str = "http://localhost:8000"

    def ai_provider(self) -> str:
        """Return the first configured LLM provider, or ``"none"``."""
        if self.GROQ_API_KEY:
            return "groq"
        if self.GEMINI_API_KEY:
            return "gemini"
        if self.ANTHROPIC_API_KEY:
            return "anthropic"
        if self.OPENAI_API_KEY:
            return "openai"
        return "none"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached settings instance."""
    return Settings()


settings = get_settings()
