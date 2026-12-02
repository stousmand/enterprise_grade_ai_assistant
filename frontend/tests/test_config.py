import pytest
from pydantic import ValidationError

from config import Settings, get_settings

ENV_VARS = (
    "API_BASE_URL",
    "USE_MOCK_API",
    "MOCK_STREAM_DELAY",
    "LANGSMITH_PROJECT_URL",
    "REQUEST_TIMEOUT_SECONDS",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults_match_spec():
    settings = Settings(_env_file=None)

    assert settings.api_base_url == "http://localhost:8000"
    assert settings.use_mock_api is True
    assert settings.mock_stream_delay == 0.05
    assert settings.langsmith_project_url is None
    assert settings.request_timeout_seconds == 30


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://api:8000")
    monkeypatch.setenv("USE_MOCK_API", "false")

    settings = Settings(_env_file=None)

    assert settings.api_base_url == "http://api:8000"
    assert settings.use_mock_api is False


def test_dotenv_file_is_loaded(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "MOCK_STREAM_DELAY=0\nLANGSMITH_PROJECT_URL=https://smith.example/p\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.mock_stream_delay == 0
    assert settings.langsmith_project_url == "https://smith.example/p"


@pytest.mark.parametrize("value", ["abc", "0", "-5"])
def test_invalid_request_timeout_is_rejected(monkeypatch, value):
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_get_settings_is_cached():
    get_settings.cache_clear()
    try:
        assert get_settings() is get_settings()
    finally:
        get_settings.cache_clear()
