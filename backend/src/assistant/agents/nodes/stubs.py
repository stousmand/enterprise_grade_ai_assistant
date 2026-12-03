"""Placeholder nodes (BE-11). Each later ticket replaces one with the real agent.

They take the shortest valid path through the graph and publish the same
activity rows the real nodes will, so the stream can be built and tested end to
end before any agent exists.
"""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime

from assistant.agents.context import AgentContext
from assistant.agents.events import activity, token
from assistant.agents.nodes.base import agent_node
from assistant.agents.nodes.response import REFUSAL
from assistant.agents.state import AgentState, last_question

NOT_BUILT = "not built yet"

OFFLINE_ANSWER = (
    "The assistant's language model isn't configured, so it can't answer yet. "
    "Set ANTHROPIC_API_KEY to enable answers."
)


@agent_node("memory")
async def memory(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    return {}


@agent_node("input_guard")
async def input_guard(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    activity("input_guard", "running")
    guard = {"verdict": "allowed", "reason": NOT_BUILT, "checked_by": "stub"}
    activity("input_guard", "done", **guard)
    return {"guard": guard}


@agent_node("supervisor")
async def supervisor(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    activity("supervisor", "running")
    activity("supervisor", "done", intent="simple_qa", route="retrieval_agent")
    return {"intent": "simple_qa"}


async def _placeholder(node: str) -> dict[str, Any]:
    activity(node, "running")
    activity(node, "done", note=NOT_BUILT)
    return {}


@agent_node("retrieval_agent")
async def retrieval_agent(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    return await _placeholder("retrieval_agent")


@agent_node("research_agent")
async def research_agent(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    return await _placeholder("research_agent")


@agent_node("tool_agent")
async def tool_agent(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    return await _placeholder("tool_agent")


@agent_node("hitl")
async def hitl(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    return await _placeholder("hitl")


def _offline(state: AgentState) -> dict[str, Any]:
    token(OFFLINE_ANSWER)
    return {"answer": OFFLINE_ANSWER, "degraded": True}


@agent_node("response_agent", fallback=_offline)
async def response_agent(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    activity("response_agent", "running")
    models = runtime.context.models
    if state.get("intent") == "blocked":
        token(REFUSAL)
        update = {"answer": REFUSAL}
    elif models is None:
        update = _offline(state)
    else:
        answer = ""
        prompt = [SystemMessage(content="Answer briefly."), HumanMessage(last_question(state))]
        async for chunk in models.smart.astream(prompt):
            answer += chunk.text
        update = {"answer": answer}
    activity("response_agent", "done")
    return update


@agent_node("validator")
async def validator(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    activity("validator", "running")
    validation = {"passed": True, "checks": {}, "note": NOT_BUILT}
    activity("validator", "done", note=NOT_BUILT)
    return {"validation": validation}
