"""The agent graph (spec §5).

```
START → input_guard ─(blocked)──────────────────────────────→ response_agent
                    └→ supervisor ─┬─ simple_qa ────→ retrieval_agent ──→ response_agent
                                   ├─ deep_research → research_agent ───→ response_agent
                                   ├─ tool_task ────→ tool_agent ─┬─────→ response_agent
                                   │                              └(approval)→ hitl → tool_agent
                                   └─ blocked ──────────────────────────→ response_agent
response_agent → validator ─(failed, retries < 2)→ response_agent
                           └─(passed, or out of retries)→ finish → END
```

The validator runs on the answer the response agent wrote, so a failed check can
send it back for another attempt; `finish` adds the checked answer to the
conversation.
"""

from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from assistant.agents.context import AgentContext
from assistant.agents.nodes import stubs
from assistant.agents.state import AgentState

MAX_RETRIES = 2

INTENT_ROUTES = {
    "simple_qa": "retrieval_agent",
    "deep_research": "research_agent",
    "tool_task": "tool_agent",
    "blocked": "response_agent",
}


def after_guard(state: AgentState) -> str:
    guard = state.get("guard") or {}
    return "response_agent" if guard.get("verdict") == "blocked" else "supervisor"


def after_supervisor(state: AgentState) -> str:
    """The agent for the intent; an unknown or missing intent gets simple retrieval."""
    return INTENT_ROUTES.get(state.get("intent") or "", "retrieval_agent")


def after_tool(state: AgentState) -> str:
    return "hitl" if state.get("pending_action") else "response_agent"


def after_validator(state: AgentState) -> str:
    validation = state.get("validation") or {}
    if validation.get("passed", True) or state.get("retries", 0) >= MAX_RETRIES:
        return "finish"
    return "response_agent"


async def finish(state: AgentState) -> dict[str, Any]:
    """Keep the answer in the conversation, so the next turn has the context."""
    return {"messages": [AIMessage(content=state.get("answer", ""))]}


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None, nodes: Any = stubs
) -> CompiledStateGraph:
    """Compile the graph. `nodes` is a module (or namespace) with one function per node."""
    graph = StateGraph(AgentState, context_schema=AgentContext)
    for name in (
        "input_guard",
        "supervisor",
        "retrieval_agent",
        "research_agent",
        "tool_agent",
        "hitl",
        "response_agent",
        "validator",
    ):
        graph.add_node(name, getattr(nodes, name))
    graph.add_node("finish", finish)

    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges("input_guard", after_guard, ["supervisor", "response_agent"])
    graph.add_conditional_edges("supervisor", after_supervisor, sorted(set(INTENT_ROUTES.values())))
    graph.add_edge("retrieval_agent", "response_agent")
    graph.add_edge("research_agent", "response_agent")
    graph.add_conditional_edges("tool_agent", after_tool, ["hitl", "response_agent"])
    graph.add_edge("hitl", "tool_agent")
    graph.add_edge("response_agent", "validator")
    graph.add_conditional_edges("validator", after_validator, ["finish", "response_agent"])
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)
