"""Frontend settings, read from environment variables and an optional .env file."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Defaults match frontend.md §2; each field maps to the upper-case env var."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    api_base_url: str = "http://localhost:8000"
    use_mock_api: bool = True
    mock_stream_delay: float = Field(default=0.05, ge=0)
    langsmith_project_url: str | None = None
    request_timeout_seconds: float = Field(default=30.0, gt=0)


@lru_cache
def get_settings() -> Settings:
    """Load settings once per process."""
    return Settings()
