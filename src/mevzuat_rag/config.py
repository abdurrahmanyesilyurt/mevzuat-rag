from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration from MEVZUAT_* environment variables (or a .env file).

    The Anthropic SDK reads ANTHROPIC_API_KEY itself; it is never stored here.
    """

    model_config = SettingsConfigDict(env_prefix="MEVZUAT_", env_file=".env", extra="ignore")

    database_url: str = "postgresql://mevzuat:mevzuat@localhost:55432/mevzuat"
    data_dir: Path = Path("data")

    embedding_model: str = "intfloat/multilingual-e5-large"
    embedding_cache_dir: str = ".cache/fastembed"
    chunk_max_chars: int = 1400

    top_k: int = 6
    candidates: int = 30  # per leg, before fusion

    answer_model: str = "claude-opus-5-5"
    answer_effort: str | None = None  # low | medium | high | xhigh | max; None = model default
    answer_max_tokens: int = 4096
