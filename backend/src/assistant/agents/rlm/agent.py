"""`research_agent`: explore, plan, run the plan, then fan out with `Send`."""

import asyncio
from typing import Any

import structlog
from langgraph.runtime import Runtime
from langgraph.types import Send

from assistant.agents.context import AgentContext
from assistant.agents.events import activity
from assistant.agents.nodes.base import agent_node, error_entry
from assistant.agents.rlm.plan import (
    Toolbox,
    default_plan,
    explore,
    run_in_sandbox,
    write_plan,
)
from assistant.agents.state import AgentState, last_question, user_of
from assistant.security.sandbox import SandboxError

log = structlog.get_logger(__name__)


def _no_research(state: AgentState) -> dict[str, Any]:
    return {"research": {"tasks": []}, "degraded": True}


@agent_node("research_agent", fallback=_no_research)
async def research_agent(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    context = runtime.context
    user = user_of(state)
    question = last_question(state)
    if context.store is None:
        raise RuntimeError("no document store is configured")

    activity("research_agent", "running", step="explore")
    catalog = explore(context, user)
    activity(
        "research_agent", "done", step="explore",
        catalog={
            "documents": catalog.get("documents", 0),
            "document_types": sorted(catalog.get("document_types", {})),
        },
    )

    activity("research_agent", "running", step="plan")
    errors: list[dict[str, str]] = []
    notes: list[str] = []
    try:
        code, source = await write_plan(context, question, catalog), "llm"
    except Exception as exc:
        if context.models is not None:
            errors.append(error_entry("research_agent", exc))
        code, source = default_plan(question), "default"

    loop = asyncio.get_running_loop()
    toolbox = Toolbox(context.store, user, loop)
    try:
        await run_in_sandbox(code, toolbox)
    except SandboxError as exc:
        log.warning("research_plan_rejected", reason=str(exc))
        activity("research_agent", "degraded", step="plan", plan=code, rejected=str(exc))
        notes.append(
            f"The generated research plan was rejected ({exc}), "
            "so a simpler keyword search was used instead."
        )
        code, source = default_plan(question), "default"
        toolbox = Toolbox(context.store, user, loop)
        await run_in_sandbox(code, toolbox)

    total = len(toolbox.tasks)
    tasks = [
        {
            "batch": task["batch"],
            "of": total,
            "question": task["question"],
            "chunks": [toolbox.chunks[i] for i in task["chunk_ids"]],
        }
        for task in toolbox.tasks
    ]
    if toolbox.dropped_batches:
        notes.append(f"Only the first {total} batches were analysed.")
    activity("research_agent", "done", step="plan", plan=code, batches=total, source=source)

    update: dict[str, Any] = {
        "plan": code,
        "research": {"plan": code, "source": source, "tasks": tasks},
        "notes": notes,
    }
    if notes:
        update["degraded"] = True
    if errors:
        update["errors"] = errors
    return update


def fan_out(state: AgentState) -> list[Send] | str:
    """One `batch_analyst` per task, or straight to aggregation if there are none."""
    tasks = (state.get("research") or {}).get("tasks") or []
    if not tasks:
        return "research_aggregate"
    return [Send("batch_analyst", task) for task in tasks]
