"""Runtime configuration. Read from environment / .env; see .env.example."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_repo_root() -> Path:
    """Source checkout root when running from the repo (editable install); otherwise
    ``HHD_HOME`` or the working directory, so a regular ``pip install .`` (e.g. the
    Docker image, WORKDIR /app) still finds policy/, config/ and data/."""
    if home := os.environ.get("HHD_HOME"):
        return Path(home).resolve()
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "pyproject.toml").exists() and (checkout / "policy").is_dir():
        return checkout
    return Path.cwd().resolve()


REPO_ROOT = _find_repo_root()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="HHD_", extra="ignore")

    # Storage
    database_url: str = f"sqlite:///{(REPO_ROOT / 'data' / 'hhd.db').as_posix()}"

    # Fast tier
    fast_model_id: str = "cardiffnlp/twitter-roberta-base-hate-latest"
    fast_model_dir: str | None = Field(default=None, description="Local fine-tuned multi-head checkpoint dir, if any.")
    fast_onnx_path: str | None = None
    fast_max_length: int = 128
    fast_device: str = "cpu"

    # Router thresholds (per-target overrides live in config/thresholds.yaml)
    threshold_low: float = 0.30
    threshold_high: float = 0.92
    threshold_strict: float = 0.97
    thresholds_path: str = (REPO_ROOT / "config" / "thresholds.yaml").as_posix()

    # Policy reasoner
    reasoner_provider: str = Field(default="stub", description="stub | anthropic | openai | local")
    reasoner_model: str = "claude-haiku-5-5"
    reasoner_timeout_s: float = 8.0
    reasoner_retries: int = 2
    reasoner_backoff_s: float = Field(default=0.5, description="Base delay before retrying a provider error; doubles each try.")
    policy_path: str = (REPO_ROOT / "policy" / "policy.md").as_posix()
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    local_llm_base_url: str | None = Field(default=None, description="OpenAI-compatible base URL, e.g. LM Studio.")

    # Harassment aggregator
    pile_on_window_hours: int = 24
    pile_on_min_authors: int = 5
    pile_on_watch_authors: int = 3
    repeat_window_days: int = 30
    repeat_min_days: int = 3
    repeat_watch_days: int = 2

    # Ingestion
    jetstream_url: str = "wss://jetstream2.us-east.bsky.network/subscribe"
    jetstream_cursor_path: str = (REPO_ROOT / "data" / "jetstream.cursor").as_posix()
    discord_token: str | None = None
    discord_guild_ids: str = Field(default="", description="Comma-separated guild ids the bot moderates.")

    # Actions
    labeler_url: str = "http://localhost:4100"
    labeler_token: str | None = None
    api_url: str = "http://localhost:8000"
    api_token: str = "dev-token"

    # Versions
    model_version: str = "fast-0.1.0"
    policy_version: str = "policy-1.0.0"


def get_settings() -> Settings:
    return Settings()
