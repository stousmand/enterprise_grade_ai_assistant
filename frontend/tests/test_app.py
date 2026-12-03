"""UI tests: run app.py with AppTest against the mock."""

import pytest
from streamlit.testing.v1 import AppTest

from auth import SESSION_EXPIRED
from components.sidebar import SIGNED_OUT
from config import get_settings


@pytest.fixture
def app(monkeypatch) -> AppTest:
    monkeypatch.setenv("USE_MOCK_API", "true")
    monkeypatch.setenv("MOCK_STREAM_DELAY", "0")
    monkeypatch.delenv("LANGSMITH_PROJECT_URL", raising=False)
    get_settings.cache_clear()
    at = AppTest.from_file("../app.py", default_timeout=10)
    at.run()
    yield at
    get_settings.cache_clear()


def chat_column(at: AppTest):
    return at.columns[0]


def activity_panel(at: AppTest):
    return at.columns[1]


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


# --- sidebar (FE-8)


def sidebar_text(at: AppTest) -> str:
    parts = [m.value for m in at.sidebar.markdown] + [c.value for c in at.sidebar.caption]
    return "\n".join(parts)


def trace_button_url(at: AppTest) -> str | None:
    buttons = at.sidebar.get("link_button")
    return buttons[0].proto.url if buttons else None


def test_sidebar_shows_user_role_mock_badge_and_thread(app):
    sign_in(app, "admin", "admin123")

    text = sidebar_text(app)
    assert "admin" in text
    assert "Administrator" in text
    assert app.session_state["thread_id"] in text
    assert "Mock API" in text  # st.badge renders as markdown


def test_trace_link_follows_each_answer(app):
    sign_in(app, "analyst", "analyst123")
    assert trace_button_url(app) is None
    assert "No trace yet." in sidebar_text(app)

    app.chat_input[0].set_value("dispute policy").run()
    first = trace_button_url(app)
    app.chat_input[0].set_value("and for business accounts?").run()
    second = trace_button_url(app)

    assert first and second
    assert second == app.session_state["last_trace_url"]
    assert first != second


def test_new_conversation_changes_the_thread_and_clears_history(app):
    sign_in(app, "analyst", "analyst123")
    app.chat_input[0].set_value("dispute policy").run()
    old_thread = app.session_state["thread_id"]

    app.sidebar.button(key="new_conversation").click().run()

    assert not app.exception
    assert app.session_state["thread_id"] != old_thread
    assert app.session_state["messages"] == []
    assert app.session_state["last_trace_url"] is None
    assert app.session_state["token"]
    assert app.session_state["thread_id"] in sidebar_text(app)


def test_log_out_returns_to_login_with_state_cleared(app):
    sign_in(app, "analyst", "analyst123")
    app.chat_input[0].set_value("dispute policy").run()

    app.sidebar.button(key="logout").click().run()

    assert not app.exception
    assert len(app.chat_input) == 0
    assert app.text_input(key="login_username")
    assert [i.value for i in app.info] == [SIGNED_OUT]
    for key in ("token", "username", "role", "client", "last_trace_url"):
        assert app.session_state[key] is None


# --- chat window (FE-9)


def test_answer_is_kept_as_the_assistant_message(app):
    sign_in(app, "analyst", "analyst123")

    app.chat_input[0].set_value("dispute policy").run()

    assert not app.exception
    messages = app.session_state["messages"]
    assert [m.role for m in messages] == ["user", "assistant"]
    assert len(app.chat_message) == 2
    assert app.chat_message[1].markdown[0].value == messages[1].content
    assert "60 days" in messages[1].content


def test_asking_twice_gives_four_messages(app):
    sign_in(app, "analyst", "analyst123")

    app.chat_input[0].set_value("dispute policy").run()
    app.chat_input[0].set_value("and for business accounts?").run()

    assert len(app.chat_message) == 4
    assert [m.role for m in app.session_state["messages"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_follow_up_shows_the_memory_activity(app):
    sign_in(app, "analyst", "analyst123")

    app.chat_input[0].set_value("dispute policy").run()
    app.chat_input[0].set_value("and for business accounts?").run()

    labels = [e.label for e in activity_panel(app).expander]
    assert any("Memory" in label and "earlier: dispute policy" in label for label in labels)


def test_history_survives_a_rerun(app):
    sign_in(app, "analyst", "analyst123")
    app.chat_input[0].set_value("dispute policy").run()

    app.run()

    assert len(app.chat_message) == 2


# --- citations and feedback (FE-10)


def test_one_expander_per_citation(app):
    sign_in(app, "analyst", "analyst123")

    app.chat_input[0].set_value("dispute policy").run()

    citations = app.session_state["messages"][-1].citations
    assert citations
    expanders = chat_column(app).expander
    assert len(expanders) == len(citations)
    assert expanders[0].label.startswith(f"{citations[0].doc_id}#{citations[0].chunk_index} · ")
    assert citations[0].excerpt in expanders[0].markdown[0].value


def test_thumbs_down_with_a_comment_is_sent_once(app):
    sign_in(app, "analyst", "analyst123")
    app.chat_input[0].set_value("dispute policy").run()
    run_id = app.session_state["messages"][-1].run_id

    app.feedback[0].set_value(0).run()
    app.text_input(key=f"comment-{run_id}").input("Missing a source").run()
    app.button(key=f"send-{run_id}").click().run()

    assert not app.exception
    feedback = app.session_state["client"].feedback
    assert [(f.run_id, f.score, f.comment) for f in feedback] == [(run_id, 0, "Missing a source")]
    assert "Thanks for your feedback." in [t.value for t in app.toast]

    app.run()  # a rated answer shows the thanks instead of the widget
    assert len(app.feedback) == 0
    assert "Thanks for your feedback." in [c.value for c in app.caption]


def test_history_survives_using_the_feedback_widget(app):
    sign_in(app, "analyst", "analyst123")
    app.chat_input[0].set_value("dispute policy").run()

    app.feedback[0].set_value(1).run()

    assert len(app.chat_message) == 2


# --- activity panel (FE-11)


def activity_labels(at: AppTest) -> list[str]:
    return [e.label for e in activity_panel(at).expander]


def test_default_question_lists_each_node_once(app):
    sign_in(app, "analyst", "analyst123")

    app.chat_input[0].set_value("dispute policy").run()

    labels = activity_labels(app)
    for node in ("Input guard", "Supervisor", "Retrieval", "Validator", "Response"):
        assert sum(label.startswith(f"**{node}**") for label in labels) == 1, node
    assert all(e.icon == ":material/check_circle:" for e in activity_panel(app).expander)


def test_research_shows_each_batch_as_its_own_row(app):
    sign_in(app, "analyst", "analyst123")

    app.chat_input[0].set_value("summarize the outages").run()

    labels = activity_labels(app)
    for step in ("plan", "batch-1", "batch-2", "batch-3", "aggregate"):
        assert any(f"Research · {step}" in label for label in labels), step
    assert "Research plan" in labels  # the plan, above the timeline


def test_rows_show_the_raw_event_json(app):
    sign_in(app, "analyst", "analyst123")

    app.chat_input[0].set_value("dispute policy").run()

    row = activity_panel(app).expander[0]
    assert row.json[0].value  # the raw event, as JSON
    assert '"node"' in row.json[0].value


def test_fallback_shows_a_degraded_row(app):
    sign_in(app, "analyst", "analyst123")

    app.chat_input[0].set_value("use the fallback search").run()

    (retrieval,) = [e for e in activity_panel(app).expander if e.label.startswith("**Retrieval**")]
    assert retrieval.icon == ":material/warning:"
    assert "fallback: bm25" in retrieval.label


def test_panel_shows_the_agent_state(app):
    sign_in(app, "analyst", "analyst123")
    assert any("Idle" in c.value for c in activity_panel(app).caption)

    app.chat_input[0].set_value("dispute policy").run()

    assert any("intent: `simple_qa`" in m.value for m in activity_panel(app).markdown)


# --- approval card (FE-12)


def approval_card_shown(at: AppTest) -> bool:
    return any("Approval needed" in m.value for m in chat_column(at).markdown)


def ask_to_reindex(at: AppTest) -> AppTest:
    sign_in(at, "admin", "admin123")
    return at.chat_input[0].set_value("reindex documents").run()


def test_admin_action_shows_the_approval_card(app):
    ask_to_reindex(app)

    assert not app.exception
    assert approval_card_shown(app)
    assert "reindex_documents" in " ".join(c.value for c in chat_column(app).caption)
    assert chat_column(app).json  # the arguments
    assert [b.label for b in chat_column(app).button] == ["Approve", "Reject"]
    assert len(app.session_state["messages"]) == 1  # only the question so far


def test_approve_resumes_the_same_thread_and_answers(app):
    ask_to_reindex(app)
    thread = app.session_state["thread_id"]

    app.button(key="approve").click().run()

    assert not app.exception
    assert not approval_card_shown(app)
    messages = app.session_state["messages"]
    assert [m.role for m in messages] == ["user", "assistant"]
    assert messages[-1].content.startswith("Approved and done.")
    assert app.session_state["thread_id"] == thread
    labels = [e.label for e in activity_panel(app).expander]
    assert any(label.startswith("**Approval**") and "approved" in label for label in labels)
    (hitl,) = [e for e in activity_panel(app).expander if e.label.startswith("**Approval**")]
    assert hitl.icon == ":material/check_circle:"


def test_reject_gives_a_rejection_message(app):
    ask_to_reindex(app)

    app.button(key="reject").click().run()

    assert not app.exception
    assert not approval_card_shown(app)
    assert app.session_state["messages"][-1].content.startswith("Cancelled:")
    labels = [e.label for e in activity_panel(app).expander]
    assert any(label.startswith("**Approval**") and "rejected" in label for label in labels)


def test_resume_is_sent_once(app):
    ask_to_reindex(app)
    app.button(key="approve").click().run()

    app.run()  # a later rerun must not resume again

    assert len(app.session_state["messages"]) == 2
    assert app.session_state["resume_decision"] is None


def test_analyst_gets_no_approval_card(app):
    sign_in(app, "analyst", "analyst123")

    app.chat_input[0].set_value("reindex documents").run()

    assert not approval_card_shown(app)
    assert app.session_state["pending_interrupt"] is None


# --- error states (FE-13)


def warnings(at: AppTest) -> list[str]:
    return [w.value for w in chat_column(at).warning]


def test_viewer_tool_question_says_no_access(app):
    sign_in(app, "viewer", "viewer123")

    app.chat_input[0].set_value("who owns the card gateway?").run()

    assert not app.exception
    assert "You don't have access to this action." in warnings(app)
    assert not [b for b in chat_column(app).button if b.label == "Retry"]


def test_rate_limit_says_how_long_to_wait(app):
    sign_in(app, "analyst", "analyst123")

    app.chat_input[0].set_value("test the rate limit").run()

    assert not app.exception
    assert any("12 seconds" in w for w in warnings(app))
    assert not [b for b in chat_column(app).button if b.label == "Retry"]


def test_fallback_answer_shows_the_degraded_banner(app):
    sign_in(app, "analyst", "analyst123")

    app.chat_input[0].set_value("use the fallback search").run()

    assert any("fallback mode" in w for w in warnings(app))
    assert app.session_state["messages"][-1].degraded is True


def test_normal_answer_has_no_banner(app):
    sign_in(app, "analyst", "analyst123")

    app.chat_input[0].set_value("dispute policy").run()

    assert warnings(app) == []


def test_disconnect_keeps_the_partial_answer_and_offers_retry(app):
    sign_in(app, "analyst", "analyst123")

    app.chat_input[0].set_value("simulate a disconnect").run()

    assert not app.exception
    failed = app.session_state["messages"][-1]
    assert failed.content  # the partial answer
    assert chat_column(app).markdown[-1].value == failed.content.strip()
    assert [e.value for e in chat_column(app).error] == [
        "Couldn't reach the assistant. Check your connection and try again."
    ]
    assert app.button(key="retry").label == "Retry"


def test_retry_sends_the_prompt_again(app):
    sign_in(app, "analyst", "analyst123")
    app.chat_input[0].set_value("simulate a disconnect").run()

    app.button(key="retry").click().run()

    assert not app.exception
    messages = app.session_state["messages"]
    assert [m.role for m in messages] == ["user", "assistant"]  # replaced, not duplicated
    assert messages[0].content == "simulate a disconnect"
    assert messages[1].error.code == "unreachable"  # the mock disconnects every time
    assert app.session_state["retry_prompt"] is None


def test_unreachable_backend_offers_retry_not_a_traceback(monkeypatch):
    monkeypatch.setenv("USE_MOCK_API", "false")
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:9")  # nothing listens here
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "2")
    get_settings.cache_clear()
    try:
        at = AppTest.from_file("../app.py", default_timeout=15)
        at.run()
        sign_in(at, "analyst", "analyst123")
        assert at.error[0].value.startswith("Sign-in failed:")

        at.session_state["token"] = "some-jwt"  # as if signed in before the backend went down
        at.run()
        at.chat_input[0].set_value("dispute policy").run()

        assert not at.exception
        assert at.session_state["messages"][-1].error.code == "unreachable"
        assert at.button(key="retry").label == "Retry"
    finally:
        get_settings.cache_clear()
