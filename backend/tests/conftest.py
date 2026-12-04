import io
import json
import logging

import pytest
import structlog
from fastapi import FastAPI
from fastapi.testclient import TestClient

from assistant.api.main import create_app
from assistant.config import Settings
from assistant.logging import configure_logging

pytest_plugins = ["pytester"]


TEST_JWT_SECRET = "test-secret-that-is-at-least-32-bytes-long"


@pytest.fixture(autouse=True)
def no_retry_backoff(monkeypatch):
    """Retries still happen in tests, without the waits between them."""
    from assistant import resilience

    monkeypatch.setattr(resilience, "BACKOFF_SECONDS", 0.0)


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, jwt_secret=TEST_JWT_SECRET, checkpoint_db=":memory:")


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings)


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


class LogCapture:
    """JSON log lines written while the fixture is active."""

    def __init__(self) -> None:
        self.stream = io.StringIO()

    @property
    def raw_lines(self) -> list[str]:
        return [line for line in self.stream.getvalue().splitlines() if line]

    @property
    def lines(self) -> list[dict]:
        return [json.loads(line) for line in self.raw_lines]

    def events(self, name: str) -> list[dict]:
        return [line for line in self.lines if line.get("event") == name]


@pytest.fixture
def logs():
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    capture = LogCapture()
    configure_logging(stream=capture.stream)
    yield capture
    root.handlers, root.level = saved_handlers, saved_level
    structlog.reset_defaults()
    structlog.contextvars.clear_contextvars()


def pytest_collection_modifyitems(config, items):
    """Skip tests marked `live` unless the run selects them with `-m live`."""
    if "live" in (config.getoption("markexpr") or ""):
        return
    skip_live = pytest.mark.skip(reason="needs real services; run with -m live")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)
