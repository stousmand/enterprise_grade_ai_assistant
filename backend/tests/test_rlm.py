"""The RLM research agent: explore, plan in the sandbox, fan out, recurse, aggregate (BE-16)."""

import json
import re
from datetime import date

import pytest
from fastapi.testclient import TestClient

from assistant.agents.context import AgentContext
from assistant.agents.rlm import batches
from assistant.agents.rlm.batches import MAX_DEPTH, analyse, merge_themes
from assistant.agents.nodes.retrieval import evidence_item
from assistant.agents.rlm.plan import REF_FIELDS, Toolbox, default_plan, extract_code
from assistant.api.main import create_app
from assistant.retrieval.ingest import Catalog, DocumentMetadata
from assistant.retrieval.search import SearchHit
from chat_helpers import (
    VIEWER,
    FakeStore,
    activity_nodes,
    chat,
    final,
    make_agent,
    make_chunk,
    scripted_models,
)
from fake_llm import prompt_text

INCIDENTS = [
    make_chunk(f"INC-{2040 + i}", 0, document_type="incident_report", text=f"Outage {i} cause.")
    for i in range(10)
]
RESTRICTED = make_chunk("SEC-900", 0, access_level="restricted", document_type="incident_report")

PLAN = """```python
incidents = search("outage root cause", k=12, document_type="incident_report")
[analyze(group, "What caused it?") for group in batch(incidents, size=4)]
```"""

CATALOG = Catalog(
    documents=[
        DocumentMetadata(
            doc_id=c.doc_id,
            title=c.title,
            department="Operations",
            document_type=c.document_type,
            access_level=c.access_level,
            created_date=date(2026, 3, 1),
        )
        for c in [*INCIDENTS, RESTRICTED]
    ],
    chunk_counts={c.doc_id: 1 for c in [*INCIDENTS, RESTRICTED]},
)


def ids_in(text: str) -> list[str]:
    return re.findall(r'<document id="([^"]+)"', text)


def smart_reply(plan: str = PLAN):
    def reply(messages):
        text = prompt_text(messages)
        if "You plan research" in text:
            return plan
        cited = ids_in(text)[:2]
        return "Two themes recur. " + " ".join(f"See [{i}]." for i in cited)

    return reply


def fast_reply(messages):
    text = prompt_text(messages)
    if "You analyse a batch" in text:
        first = ids_in(text)[0]
        return json.dumps(
            {"summary": f"Certificates expired [{first}].", "themes": ["Certificate expiry"]}
        )
    if "You check answers" in text:
        return json.dumps({"grounded": True})
    return json.dumps({"intent": "deep_research", "plan": "Research the incidents."})


def models(plan: str = PLAN):
    return scripted_models(fast=fast_reply, smart=smart_reply(plan))


def research(settings, question="Summarize the outages", plan=PLAN, user=None, store=None):
    chosen = models(plan)
    agent = make_agent(
        settings, chosen, store=store or FakeStore(INCIDENTS), catalog=CATALOG
    )
    kwargs = {"user": user} if user else {}
    events = chat(TestClient(create_app(settings, agent=agent)), settings, question, **kwargs)
    return events, chosen


def research_steps(events):
    return [
        e.data["detail"].get("step")
        for e in events
        if e.event == "activity"
        and e.data["node"] == "research_agent"
        and e.data["status"] == "done"
    ]


def analyst_calls(chosen):
    return [c for c in chosen.fast.calls if "You analyse a batch" in prompt_text(c)]


# --- the plan runs in the sandbox


def test_the_plan_runs_in_the_sandbox_and_schedules_batches(settings):
    events, chosen = research(settings)

    plan_rows = [
        e.data["detail"]
        for e in events
        if e.event == "activity" and e.data["detail"].get("step") == "plan"
        and e.data["status"] == "done"
    ]
    assert plan_rows[0]["batches"] == 3  # 10 incidents in batches of 4
    assert plan_rows[0]["source"] == "llm"
    assert plan_rows[0]["plan"].startswith('incidents = search("outage root cause"')


def test_a_plan_with_a_forbidden_construct_is_rejected_and_disclosed(settings):
    bad = "```python\nimport os\n[analyze(c, 'q') for c in batch(search('x'), size=4)]\n```"
    events, _ = research(settings, plan=bad)

    rejected = [
        e.data["detail"]
        for e in events
        if e.event == "activity" and e.data["status"] == "degraded"
        and e.data["detail"].get("step") == "plan"
    ]
    assert rejected and "forbidden import (line 1)" in rejected[0]["rejected"]
    data = final(events)
    assert "research plan was rejected (forbidden import (line 1))" in data["answer"]
    assert data["degraded"] is True
    assert "batch-1" in research_steps(events)  # the keyword plan still ran


def test_the_planner_sees_the_catalog_but_no_document_text(settings):
    _, chosen = research(settings)

    (planner,) = [c for c in chosen.smart.calls if "You plan research" in prompt_text(c)]
    sent = prompt_text(planner)
    assert "'documents': 10" in sent  # the analyst's catalog: no restricted document
    assert "Outage 1 cause." not in sent


def test_plan_functions_only_return_metadata_refs(settings):
    import asyncio

    async def go():
        toolbox = Toolbox(FakeStore(INCIDENTS), VIEWER, asyncio.get_running_loop())
        return await asyncio.to_thread(toolbox.search, "outage", 3)

    refs = asyncio.run(go())
    assert refs and all(set(ref) == set(REF_FIELDS) for ref in refs)


def test_a_viewers_plan_never_gets_restricted_chunks(settings):
    store = FakeStore([RESTRICTED, *INCIDENTS])
    events, chosen = research(settings, user=VIEWER, store=store)

    sent = " ".join(prompt_text(c) for c in analyst_calls(chosen))
    assert "SEC-900" not in sent
    assert "SEC-900" not in json.dumps(final(events))


def test_default_plan_quotes_the_question_safely():
    plan = default_plan('Why did "it" fail?\nimport os')
    assert plan.count("\n") == 1 and "import os" in plan  # inside a string literal
    from assistant.security.sandbox import check_plan

    check_plan(plan)


def test_extract_code_from_a_fence_or_bare_reply():
    assert extract_code("Here:\n```python\nx = 1\n```\nDone") == "x = 1"
    assert extract_code("x = 2") == "x = 2"


# --- fan-out and recursion


def test_n_batches_produce_n_batch_analyst_calls(settings):
    events, chosen = research(settings)

    assert len(analyst_calls(chosen)) == 3
    batch_steps = sorted(s for s in research_steps(events) if s.startswith("batch"))
    assert batch_steps == ["batch-1", "batch-2", "batch-3"]


def items(n):
    return [evidence_item(SearchHit(chunk=c, score=1.0)) for c in INCIDENTS[:n]]


@pytest.mark.parametrize(("size", "calls", "depth"), [(4, 1, 0), (8, 2, 1), (10, 4, 2)])
async def test_an_oversized_batch_splits_and_recursion_stops_at_depth_2(
    settings, size, calls, depth
):
    chosen = models()
    context = AgentContext(settings=settings, models=chosen)
    findings, reached, errors = await analyse(context, items(size), "q")

    assert len(chosen.fast.calls) == len(findings) == calls
    assert reached == depth <= MAX_DEPTH
    assert errors == []


async def test_past_the_depth_limit_a_batch_is_cut_to_size(settings, monkeypatch):
    monkeypatch.setattr(batches, "MAX_BATCH_CHUNKS", 1)
    chosen = models()
    context = AgentContext(settings=settings, models=chosen)
    findings, reached, _ = await analyse(context, items(10), "q")

    assert reached == MAX_DEPTH
    assert len(chosen.fast.calls) == 2**MAX_DEPTH  # four leaves, each cut to one chunk
    for call in chosen.fast.calls:
        assert len(ids_in(prompt_text(call))) == 1


async def test_without_a_model_batches_are_summarised_from_the_text(settings):
    findings, _, _ = await analyse(AgentContext(settings=settings), items(2), "q")
    assert "[INC-2040#0]" in findings[0].summary and "[INC-2041#0]" in findings[0].summary


# --- aggregation


def test_the_aggregated_answer_keeps_citations_from_the_batches(settings):
    events, chosen = research(settings)

    data = final(events)
    cited = {f"{c['doc_id']}#{c['chunk_index']}" for c in data["citations"]}
    assert cited and cited <= {f"{c.doc_id}#0" for c in INCIDENTS}
    (answer_call,) = [
        c
        for c in chosen.smart.calls
        if "You are the internal knowledge assistant" in prompt_text(c)
    ]
    sent = prompt_text(answer_call)
    assert "<research_findings" in sent and "Certificates expired" in sent


def test_merge_themes_counts_across_batches():
    findings = [
        {"themes": ["Certificate expiry", "Failover"]},
        {"themes": ["certificate  expiry"]},
        {"themes": ["Change freeze", "Failover"]},
    ]
    assert merge_themes(findings) == ["Certificate expiry", "Failover", "Change freeze"]


def test_activity_events_include_plan_batches_and_aggregate(settings):
    events, _ = research(settings)

    steps = research_steps(events)
    assert steps[:2] == ["explore", "plan"]
    assert sorted(s for s in steps if s.startswith("batch")) == ["batch-1", "batch-2", "batch-3"]
    assert steps[-1] == "aggregate"
    aggregate = [
        e.data["detail"]
        for e in events
        if e.event == "activity" and e.data["detail"].get("step") == "aggregate"
        and e.data["status"] == "done"
    ][0]
    assert aggregate["themes"] == ["Certificate expiry"]
    batch_row = [
        e.data["detail"]
        for e in events
        if e.event == "activity" and e.data["detail"].get("step") == "batch-1"
        and e.data["status"] == "done"
    ][0]
    assert {"batch", "of", "depth", "documents"} <= set(batch_row)
    assert activity_nodes(events, "done")[-2:] == ["response_agent", "validator"]


def test_the_whole_research_path_offline(settings):
    offline = settings.model_copy(update={"anthropic_api_key": None, "pinecone_api_key": None})
    with TestClient(create_app(offline)) as client:
        events = chat(client, offline, "Summarize the outages and their root causes")

    steps = research_steps(events)
    assert "aggregate" in steps and any(s.startswith("batch") for s in steps)
    assert final(events)["citations"]
