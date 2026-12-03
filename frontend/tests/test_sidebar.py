import pytest

from components.sidebar import role_label, trace_link
from config import Settings
from state import init_state

PROJECT = "https://smith.example/o/1/projects/p/2"


def settings(project_url: str | None = None) -> Settings:
    return Settings(_env_file=None, langsmith_project_url=project_url)


@pytest.fixture
def state() -> dict:
    session: dict = {}
    init_state(session)
    return session


def test_trace_link_is_the_last_runs_trace(state):
    state["last_trace_url"] = "https://smith.example/r/run-1"

    assert trace_link(state, settings(PROJECT)) == "https://smith.example/r/run-1"


def test_trace_link_falls_back_to_the_project(state):
    assert trace_link(state, settings(PROJECT)) == PROJECT


def test_trace_link_is_none_without_either(state):
    assert trace_link(state, settings()) is None


def test_empty_project_url_counts_as_unset(state):
    assert trace_link(state, settings("")) is None


@pytest.mark.parametrize(
    ("role", "label"),
    [("viewer", "Viewer"), ("analyst", "Analyst"), ("admin", "Administrator")],
)
def test_role_label_names_each_role(role, label):
    assert role_label(role) == label


def test_unknown_role_is_shown_unchanged():
    assert role_label("auditor") == "auditor"
