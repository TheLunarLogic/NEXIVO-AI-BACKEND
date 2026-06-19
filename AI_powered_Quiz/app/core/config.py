"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Global application settings."""

    # Quiz defaults
    DEFAULT_NUM_QUESTIONS: int = 4
    MAX_NUM_QUESTIONS: int = 10

    # PDF validation
    MIN_PDF_TEXT_LENGTH: int = 200  # characters — below this, reject as scanned

    # Chunking
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200

    # LLM
    LLM_TEMPERATURE: float = 0.3
    LLM_MAX_RETRIES: int = 2
    LLM_TIMEOUT: int = 90  # seconds

    # Embedding deduplication
    SIMILARITY_THRESHOLD: float = 0.92  # cosine similarity above this → duplicate

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
