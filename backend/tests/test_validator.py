"""The validator: citations, grounding, PII, brand rules and the retry loop (BE-14)."""

import json

import pytest
from fastapi.testclient import TestClient

from assistant.agents.context import AgentContext
from assistant.agents.nodes.response import NO_EVIDENCE, REFUSAL
from assistant.agents.nodes.retrieval import evidence_item
from assistant.agents.nodes.validator import (
    DISCLOSURE,
    brand_issues,
    citation_issues,
    strip_unknown_citations,
    validator,
)
from assistant.agents.routing import MAX_RETRIES
from assistant.api.main import create_app
from assistant.retrieval.search import SearchHit
from assistant.security.pii import luhn_valid, redact
from chat_helpers import (
    FakeStore,
    activity_nodes,
    call_node,
    chat,
    final,
    make_agent,
    make_chunk,
    scripted_models,
    state_for,
)
from fake_llm import prompt_text, replies

POLICY = make_chunk("POL-014", 2, text="Customers may dispute a card transaction within 60 days.")
EVIDENCE = [evidence_item(SearchHit(chunk=POLICY, score=0.9))]

GOOD = "Customers can dispute a card transaction within 60 days [POL-014#2]."
INVENTED = "Customers can dispute within 60 days [POL-014#2], or 90 for gold cards [POL-999#0]."

GROUNDED = json.dumps({"grounded": True, "unsupported": []})
UNGROUNDED = json.dumps({"grounded": False, "unsupported": ["90 days for gold cards"]})
ROUTE = json.dumps({"intent": "simple_qa", "plan": "Search and answer."})


def context(settings, fast=GROUNDED, models=True):
    return AgentContext(
        settings=settings, models=scripted_models(fast=fast) if models else None
    )


def answered(answer, **fields):
    return state_for("How long do I have to dispute?", evidence=EVIDENCE, answer=answer, **fields)


# --- citations


def test_an_invented_citation_fails_the_check():
    assert citation_issues(INVENTED, EVIDENCE) == ["unknown citation [POL-999#0]"]
    assert citation_issues(GOOD, EVIDENCE) == []


def test_an_answer_from_evidence_must_cite_something():
    assert citation_issues("Customers have 60 days.", EVIDENCE) == ["the answer cites no sources"]
    assert citation_issues("Nothing found.", []) == []


async def test_an_invented_citation_triggers_a_retry(settings, monkeypatch):
    run = await call_node(validator, answered(INVENTED), context(settings), monkeypatch)

    assert run.update["validation"] == {
        "passed": False,
        "retry": True,
        "issues": ["unknown citation [POL-999#0]"],
    }
    assert run.update["retries"] == 1
    assert run.done("validator")["citations"] == "1 issue(s)"


def test_invented_citations_are_stripped_when_giving_up():
    assert strip_unknown_citations(INVENTED, EVIDENCE) == (
        "Customers can dispute within 60 days [POL-014#2], or 90 for gold cards."
    )


# --- grounding


async def test_a_grounded_answer_passes_and_the_row_lists_each_check(settings, monkeypatch):
    run = await call_node(validator, answered(GOOD), context(settings), monkeypatch)

    assert run.update["validation"] == {"passed": True, "retry": False, "issues": []}
    assert run.update["answer"] == GOOD
    assert [c["doc_id"] for c in run.update["citations"]] == ["POL-014"]
    assert run.done("validator") == {
        "citations": "ok",
        "grounding": "pass",
        "brand": "ok",
        "retries": 0,
        "pii": "none",
        "result": "passed",
    }


async def test_an_ungrounded_answer_fails_and_triggers_a_retry(settings, monkeypatch):
    ctx = context(settings, fast=UNGROUNDED)
    run = await call_node(validator, answered(GOOD), ctx, monkeypatch)

    assert run.update["validation"]["retry"] is True
    assert run.update["validation"]["issues"] == [
        "not supported by the documents: 90 days for gold cards"
    ]
    assert run.done("validator")["grounding"] == "fail"
    (call,) = ctx.models.fast.calls
    sent = prompt_text(call)
    assert '<document id="POL-014#2"' in sent and f"<answer>{GOOD}</answer>" in sent


@pytest.mark.parametrize("fast", ["not json", replies(TimeoutError())])
async def test_a_failing_grounding_check_is_skipped_not_failed(settings, monkeypatch, fast):
    run = await call_node(validator, answered(GOOD), context(settings, fast), monkeypatch)

    assert run.update["validation"]["passed"] is True
    assert run.done("validator")["grounding"] == "skipped"
    assert run.update["errors"][0]["node"] == "validator"


async def test_without_a_model_grounding_is_skipped(settings, monkeypatch):
    run = await call_node(validator, answered(GOOD), context(settings, models=False), monkeypatch)
    assert run.done("validator")["grounding"] == "skipped"
    assert run.update["validation"]["passed"] is True


@pytest.mark.parametrize("answer", [REFUSAL, NO_EVIDENCE])
async def test_fixed_replies_are_not_checked(settings, monkeypatch, answer):
    ctx = context(settings, fast=UNGROUNDED)
    intent = "blocked" if answer == REFUSAL else None
    state = state_for("q", evidence=[], answer=answer, intent=intent)
    run = await call_node(validator, state, ctx, monkeypatch)

    assert run.update["validation"]["passed"] is True
    assert ctx.models.fast.calls == []


# --- the retry loop stops after MAX_RETRIES


async def test_the_loop_gives_up_after_two_retries_with_a_disclosure(settings, monkeypatch):
    ctx = context(settings, fast=UNGROUNDED)
    for retries in range(MAX_RETRIES):
        run = await call_node(validator, answered(INVENTED, retries=retries), ctx, monkeypatch)
        assert run.update["validation"]["retry"] is True
        assert run.update["retries"] == retries + 1

    run = await call_node(validator, answered(INVENTED, retries=MAX_RETRIES), ctx, monkeypatch)
    assert run.update["validation"]["retry"] is False
    assert run.update["validation"]["passed"] is False
    assert "retries" not in run.update
    assert run.update["answer"].endswith(DISCLOSURE)
    assert "[POL-999#0]" not in run.update["answer"]
    row = [a for a in run.activities if a["node"] == "validator"][-1]
    assert row["status"] == "degraded" and row["detail"]["result"] == "disclosed"


def fast_by_prompt(grounding):
    """Route every question as simple_qa; answer grounding checks from `grounding`."""

    def reply(messages):
        text = prompt_text(messages)
        return grounding(messages) if "You check answers" in text else ROUTE

    return reply


def test_through_the_graph_an_answer_is_retried_then_passes(settings):
    smart = replies(INVENTED, GOOD)
    models = scripted_models(fast=fast_by_prompt(replies(GROUNDED)), smart=smart)
    agent = make_agent(settings, models, store=FakeStore([POLICY]))
    events = chat(TestClient(create_app(settings, agent=agent)), settings, "dispute window?")

    assert activity_nodes(events, "done").count("validator") == 2
    assert len(models.smart.calls) == 2
    assert "unknown citation [POL-999#0]" in prompt_text(models.smart.calls[1])
    data = final(events)
    assert data["answer"] == GOOD
    # Only the first draft streamed; the retry was tagged no_stream.
    tokens = "".join(e.data["text"] for e in events if e.event == "token")
    assert tokens == INVENTED


def test_through_the_graph_the_loop_stops_after_two_retries(settings):
    models = scripted_models(fast=fast_by_prompt(replies(UNGROUNDED)), smart=INVENTED)
    agent = make_agent(settings, models, store=FakeStore([POLICY]))
    events = chat(TestClient(create_app(settings, agent=agent)), settings, "dispute window?")

    assert len(models.smart.calls) == 1 + MAX_RETRIES
    assert final(events)["answer"].endswith(DISCLOSURE)
    assert [c["doc_id"] for c in final(events)["citations"]] == ["POL-014"]


# --- PII


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Contact dana.reyes@bank.example for help.", "email"),
        ("The card 4111 1111 1111 1111 was blocked.", "card"),
        ("Card 4111-1111-1111-1111 was blocked.", "card"),
        ("Account 12345678 is frozen.", "account"),
        ("Transfer to GB29 NWBK 6016 1331 9268 19 today.", "iban"),
        ("Call +44 20 7946 0958 for support.", "phone"),
    ],
)
def test_personal_data_is_redacted(text, kind):
    result = redact(text)
    assert result.counts == {kind: 1}
    assert "[redacted" in result.text


@pytest.mark.parametrize(
    "text",
    [
        "INC-2041 started on 2026-03-01 and cost 500 USD [POL-014#2].",
        "Customers have 60 days; disputes over 1,500 USD need a form.",
        "Release 5.0 shipped in 2026 with 1284 chunks indexed.",
    ],
)
def test_identifiers_dates_and_amounts_are_kept(text):
    assert redact(text).text == text


def test_luhn():
    assert luhn_valid("4111111111111111") and not luhn_valid("4111111111111112")


async def test_the_validator_redacts_emails_and_account_numbers(settings, monkeypatch):
    answer = "Write to ops@bank.example quoting account 12345678 [POL-014#2]."
    run = await call_node(validator, answered(answer), context(settings), monkeypatch)

    assert run.update["answer"] == (
        "Write to [redacted email] quoting account [redacted account number] [POL-014#2]."
    )
    assert run.done("validator")["pii"] == "2 redacted"
    assert [c["doc_id"] for c in run.update["citations"]] == ["POL-014"]


# --- brand rules


@pytest.mark.parametrize(
    ("text", "issue"),
    [
        ("Great news 🎉 [POL-014#2].", "uses emojis"),
        ("Your money is guaranteed [POL-014#2].", "over-promises ('guaranteed')"),
        ("lol, it's 60 days [POL-014#2].", "informal wording ('lol')"),
        ("Act now! Today! [POL-014#2]", "too many exclamation marks"),
    ],
)
def test_brand_rules(text, issue):
    assert brand_issues(text) == [issue]


def test_a_plain_professional_answer_meets_the_brand_rules():
    assert brand_issues(GOOD) == []


async def test_a_brand_failure_triggers_a_retry(settings, monkeypatch):
    run = await call_node(validator, answered("lol " + GOOD), context(settings), monkeypatch)
    assert run.update["validation"]["retry"] is True
    assert run.done("validator")["brand"] == "informal wording ('lol')"
