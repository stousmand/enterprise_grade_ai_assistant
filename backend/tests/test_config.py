from pathlib import Path

import pytest
from pydantic import ValidationError

from assistant.config import RateLimit, Settings, get_settings

ENV_VARS = (
    "ANTHROPIC_API_KEY",
    "PINECONE_API_KEY",
    "LANGSMITH_API_KEY",
    "JWT_SECRET",
    "JWT_EXPIRE_MINUTES",
    "PINECONE_INDEX",
    "LANGSMITH_TRACING",
    "LANGSMITH_PROJECT",
    "HYBRID_ALPHA",
    "RATE_LIMIT_VIEWER",
    "RATE_LIMIT_ANALYST",
    "RATE_LIMIT_ADMIN",
    "TOOL_TIMEOUT_SECONDS",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults_match_spec():
    settings = Settings(_env_file=None)

    assert settings.jwt_expire_minutes == 60
    assert settings.pinecone_index == "bank-kb"
    assert settings.langsmith_tracing is True
    assert settings.langsmith_project == "enterprise-ai-assistant"
    assert settings.hybrid_alpha == 0.6
    assert settings.rate_limit_viewer == RateLimit(capacity=10, refill_seconds=60)
    assert settings.rate_limit_analyst == RateLimit(capacity=20, refill_seconds=60)
    assert settings.rate_limit_admin == RateLimit(capacity=40, refill_seconds=60)
    assert settings.tool_timeout_seconds == 15


def test_secrets_have_no_defaults_and_import_without_them():
    settings = Settings(_env_file=None)

    assert settings.anthropic_api_key is None
    assert settings.pinecone_api_key is None
    assert settings.langsmith_api_key is None
    assert settings.jwt_secret is None


def test_secrets_are_masked_when_printed(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-very-secret")

    settings = Settings(_env_file=None)

    assert "sk-very-secret" not in repr(settings)
    assert settings.anthropic_api_key.get_secret_value() == "sk-very-secret"


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("PINECONE_INDEX", "test-index")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("HYBRID_ALPHA", "0.25")
    monkeypatch.setenv("RATE_LIMIT_VIEWER", "3/60")

    settings = Settings(_env_file=None)

    assert settings.pinecone_index == "test-index"
    assert settings.langsmith_tracing is False
    assert settings.hybrid_alpha == 0.25
    assert settings.rate_limit_viewer == RateLimit(capacity=3, refill_seconds=60)


def test_dotenv_file_is_loaded(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("JWT_SECRET=from-dotenv\nTOOL_TIMEOUT_SECONDS=5\n", encoding="utf-8")

    settings = Settings(_env_file=env_file)

    assert settings.jwt_secret.get_secret_value() == "from-dotenv"
    assert settings.tool_timeout_seconds == 5


def test_env_example_lists_every_setting():
    example = Path(__file__).parents[1] / ".env.example"
    names = {
        line.split("=", 1)[0].strip()
        for line in example.read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    }

    assert names == {field.upper() for field in Settings.model_fields}


@pytest.mark.parametrize("value", [" 10 / 60 ", "10/60"])
def test_rate_limit_string_parses(monkeypatch, value):
    monkeypatch.setenv("RATE_LIMIT_ADMIN", value)

    assert Settings(_env_file=None).rate_limit_admin == RateLimit(
        capacity=10, refill_seconds=60
    )


@pytest.mark.parametrize("value", ["10", "ten/60", "10/0", "-1/60", "10/60/5"])
def test_malformed_rate_limit_is_rejected(monkeypatch, value):
    monkeypatch.setenv("RATE_LIMIT_ANALYST", value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("HYBRID_ALPHA", "1.5"),
        ("HYBRID_ALPHA", "-0.1"),
        ("TOOL_TIMEOUT_SECONDS", "0"),
        ("TOOL_TIMEOUT_SECONDS", "abc"),
    ],
)
def test_out_of_range_values_are_rejected(monkeypatch, name, value):
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    ("role", "capacity"), [("viewer", 10), ("analyst", 20), ("admin", 40)]
)
def test_rate_limit_for_role(role, capacity):
    assert Settings(_env_file=None).rate_limit_for(role).capacity == capacity


def test_rate_limit_for_unknown_role_raises():
    with pytest.raises(ValueError, match="unknown role"):
        Settings(_env_file=None).rate_limit_for("superuser")


def test_get_settings_is_cached():
    get_settings.cache_clear()
    try:
        assert get_settings() is get_settings()
    finally:
        get_settings.cache_clear()


LIVE_TEST = """
import pytest

@pytest.mark.live
def test_needs_keys():
    pass

def test_offline():
    pass
"""


def test_live_tests_are_skipped_by_default(pytester):
    pytester.makeconftest((Path(__file__).parent / "conftest.py").read_text())
    pytester.makepyfile(LIVE_TEST)

    pytester.runpytest().assert_outcomes(passed=1, skipped=1)


def test_live_tests_run_with_marker(pytester):
    pytester.makeconftest((Path(__file__).parent / "conftest.py").read_text())
    pytester.makepyfile(LIVE_TEST)

    pytester.runpytest("-m", "live").assert_outcomes(passed=1, deselected=1)
