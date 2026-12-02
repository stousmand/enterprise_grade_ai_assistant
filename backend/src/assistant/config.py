"""Backend settings, read from environment variables and an optional .env file."""

from functools import lru_cache
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field, PositiveInt, SecretStr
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
