"""Backend settings, read from environment variables and an optional .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    PositiveInt,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class RateLimit(BaseModel):
    """A token bucket: `capacity` requests, refilled over `refill_seconds`."""

    capacity: PositiveInt
    refill_seconds: PositiveInt


def _parse_rate_limit(value: Any) -> Any:
    """Accept the "capacity/refill-seconds" form used in .env, e.g. "10/60"."""
    if not isinstance(value, str):
        return value
    capacity, sep, refill = value.partition("/")
    if not sep:
        raise ValueError("rate limit must look like 'capacity/refill_seconds', e.g. '10/60'")
    return {"capacity": capacity.strip(), "refill_seconds": refill.strip()}


# backend/, so the default paths work whatever the working directory is.
BACKEND_DIR = Path(__file__).resolve().parents[2]

# NoDecode stops pydantic-settings from JSON-decoding the env value first.
RateLimitSetting = Annotated[RateLimit, NoDecode, BeforeValidator(_parse_rate_limit)]


class Settings(BaseSettings):
    """Defaults match backend.md §13; each field maps to the upper-case env var.

    Secrets default to None so the app can import without them; the code that
    needs a secret checks for it and fails with a clear error.
    """

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    anthropic_api_key: SecretStr | None = None
    pinecone_api_key: SecretStr | None = None
    langsmith_api_key: SecretStr | None = None
    jwt_secret: SecretStr | None = None

    jwt_expire_minutes: PositiveInt = 60
    pinecone_index: str = "bank-kb"
    langsmith_tracing: bool = True
    langsmith_project: str = "enterprise-ai-assistant"
    hybrid_alpha: float = Field(default=0.6, ge=0, le=1)
    rate_limit_viewer: RateLimitSetting = RateLimit(capacity=10, refill_seconds=60)
    rate_limit_analyst: RateLimitSetting = RateLimit(capacity=20, refill_seconds=60)
    rate_limit_admin: RateLimitSetting = RateLimit(capacity=40, refill_seconds=60)
    tool_timeout_seconds: float = Field(default=15.0, gt=0)
    # MCP directory server (BE-18): blank runs the built-in one over stdio.
    mcp_enabled: bool = True
    mcp_server_command: str = ""

    # Agent (BE-11). The model names follow spec §2.
    llm_fast: str = "claude-haiku-5-5"
    llm_smart: str = "claude-sonnet-5-5"
    llm_timeout_seconds: float = Field(default=30.0, gt=0)

    # Fault injection for demos (BE-21): force that dependency's failure path.
    fault_llm: bool = False
    fault_pinecone: bool = False
    fault_mcp: bool = False

    # Memory (BE-20): past MEMORY_MAX_TURNS turns, all but the last MEMORY_KEEP_TURNS
    # are folded into the thread's summary.
    memory_max_turns: int = Field(default=6, ge=2)
    memory_keep_turns: int = Field(default=2, ge=1)
    docs_dir: Path = Path("data/docs")
    checkpoint_db: str = "data/checkpoints.sqlite"  # or ":memory:"

    @field_validator("docs_dir", mode="after")
    @classmethod
    def _docs_under_backend(cls, value: Path) -> Path:
        """Relative paths are relative to backend/, not the working directory."""
        return value if value.is_absolute() else BACKEND_DIR / value

    @field_validator("checkpoint_db", mode="after")
    @classmethod
    def _checkpoints_under_backend(cls, value: str) -> str:
        if value == ":memory:" or Path(value).is_absolute():
            return value
        return str(BACKEND_DIR / value)

    @model_validator(mode="after")
    def _memory_keeps_fewer_turns_than_it_allows(self) -> "Settings":
        if self.memory_keep_turns >= self.memory_max_turns:
            raise ValueError("MEMORY_KEEP_TURNS must be less than MEMORY_MAX_TURNS")
        return self

    def rate_limit_for(self, role: str) -> RateLimit:
        """The rate limit for a role: viewer, analyst or admin."""
        try:
            return getattr(self, f"rate_limit_{role}")
        except AttributeError:
            raise ValueError(f"unknown role: {role!r}") from None


@lru_cache
def get_settings() -> Settings:
    """Load settings once per process."""
    return Settings()
