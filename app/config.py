"""
CiteGuard Configuration Management

Loads environment variables from .env using pydantic-settings with safe defaults.
Provides a cached get_settings() function for use across the application.
"""

from functools import lru_cache
import os
from pathlib import Path
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def get_data_root() -> Path:
    """Resolve the active CiteGuard data root directory dynamically from CITEGUARD_DATA_ROOT."""
    root = os.getenv("CITEGUARD_DATA_ROOT", "").strip()
    return Path(root) if root else Path("data")


class Settings(BaseSettings):
    """
    Application configuration loaded from environment variables.

    Safe defaults ensure the app can be imported in CI/tests without a valid
    GROQ_API_KEY. Use require_groq_key() when an LLM call actually needs it.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Groq API
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"
    groq_judge_model: str = "openai/gpt-oss-120b"

    # Embeddings ("local" = FastEmbed ONNX, "gemini" = Google Gemini REST API)
    embedding_provider: str = "local"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    gemini_api_key: str = ""
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_embedding_dim: int = 768

    # Retrieval & Semantic Cache
    enable_reranker: bool = True
    semantic_cache_threshold: float = 0.85
    top_k_dense: int = 10
    top_k_sparse: int = 10
    top_n_rerank: int = 5
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Storage Paths
    index_dir: str = "data/indexes"
    cache_dir: str = "data/cache"
    sample_docs_dir: str = "data/sample_docs"

    # Stage 5 API Security
    allowed_origins: str = "http://localhost:8501"
    app_env: str = "development"

    @model_validator(mode="after")
    def _apply_data_root(self) -> "Settings":
        import os
        root = os.getenv("CITEGUARD_DATA_ROOT")
        if root:
            self.index_dir = str(Path(root) / "indexes")
            self.cache_dir = str(Path(root) / "cache")
            self.sample_docs_dir = str(Path(root) / "sample_docs")
        return self

    def require_groq_key(self) -> str:
        """
        Raise ValueError if GROQ_API_KEY is not set.
        Call this before making actual LLM API calls.
        """
        if not self.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is required but not set. "
                "Please set it in your .env file or environment variables."
            )
        return self.groq_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Get cached Settings instance.

    Uses functools.lru_cache to ensure a single Settings object
    is used throughout the application lifetime.
    """
    return Settings()
