"""Application settings loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed application settings.

    All settings are overridable via environment variables. Names map 1-to-1:
    `SENTINEL_TRIAGE_MODEL=...` overrides `triage_model`.
    """

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_prefix="SENTINEL_",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM provider keys (not prefixed: standard names) ---
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")

    # --- Model routing ---
    triage_model: str = "llama-3.3-70b-versatile"
    synthesis_model: str = "claude-sonnet-4-5"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # --- Database ---
    db_url: str = "postgresql+psycopg://sentinel:sentinel@localhost:5433/sentinel"

    # --- Retrieval ---
    retrieval_top_k: int = 8
    retrieval_dense_weight: float = 0.6
    retrieval_bm25_weight: float = 0.4

    # --- Eval ---
    golden_set_path: Path = PROJECT_ROOT / "data" / "golden_incidents.json"
    replay_regression_threshold: float = 0.05

    # --- Observability ---
    log_level: str = "INFO"
    log_format: str = "json"  # json | console

    # --- Cost guardrails ---
    max_tokens_per_incident: int = 50_000
    max_cost_usd_per_incident: float = 0.50

    # --- Paths ---
    data_dir: Path = PROJECT_ROOT / "data"
    postmortems_dir: Path = PROJECT_ROOT / "data" / "postmortems"
    runbooks_dir: Path = PROJECT_ROOT / "data" / "runbooks"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings accessor."""
    return Settings()  # type: ignore[call-arg]
