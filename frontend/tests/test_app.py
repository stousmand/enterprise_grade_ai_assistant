"""UI tests: run app.py with AppTest against the mock."""

import pytest
from streamlit.testing.v1 import AppTest

from auth import SESSION_EXPIRED
from config import get_settings


@pytest.fixture
def app(monkeypatch) -> AppTest:
    monkeypatch.setenv("USE_MOCK_API", "true")
    monkeypatch.setenv("MOCK_STREAM_DELAY", "0")
    get_settings.cache_clear()
    at = AppTest.from_file("../app.py", default_timeout=10)
    at.run()
    yield at
    get_settings.cache_clear()


def sign_in(at: AppTest, username: str, password: str) -> AppTest:
    at.text_input(key="login_username").input(username)
    at.text_input(key="login_password").input(password)
    at.button[0].click()
    return at.run()


def test_only_the_login_form_shows_at_first(app):
    assert not app.exception
    assert app.text_input(key="login_username")
    assert len(app.chat_input) == 0


def test_wrong_password_shows_an_error_and_no_chat(app):
    sign_in(app, "viewer", "wrong")

    assert [e.value for e in app.error] == ["Invalid username or password."]
    assert len(app.chat_input) == 0
    assert app.session_state["token"] is None


def test_valid_login_shows_the_chat(app):
    sign_in(app, "analyst", "analyst123")

    assert not app.exception
    assert len(app.chat_input) == 1
    assert app.session_state["role"] == "analyst"
    assert "Agent activity" in [h.value for h in app.subheader]


def test_asking_streams_an_answer(app):
    sign_in(app, "analyst", "analyst123")

    app.chat_input[0].set_value("dispute policy").run()

    assert not app.exception
    assert any("60 days" in m.value for m in app.markdown)


def test_a_401_returns_to_login_with_a_notice(app):
    sign_in(app, "analyst", "analyst123")
    app.session_state["token"] = "garbage"

    app.chat_input[0].set_value("dispute policy").run()

    assert not app.exception
    assert len(app.chat_input) == 0
    assert app.text_input(key="login_username")
    assert [i.value for i in app.info] == [SESSION_EXPIRED]
