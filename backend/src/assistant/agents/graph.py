"""The agent graph (spec §5).

```
START → memory → input_guard ─(blocked)─────────────────────────→ response_agent
                 └→ supervisor ─┬─ simple_qa ────→ retrieval_agent ──→ response_agent
                                ├─ deep_research → research_agent ─(Send ×N)→ batch_analyst
                                │                    → research_aggregate → response_agent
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
from assistant.agents.rlm.agent import fan_out
from assistant.agents.rlm.batches import batch_analyst, research_aggregate
from assistant.agents.routing import (
    INTENT_ROUTES,
    after_guard,
    after_supervisor,
    after_tool,
    after_validator,
)
from assistant.agents.state import AgentState


async def finish(state: AgentState) -> dict[str, Any]:
    """Keep the answer in the conversation, so the next turn has the context."""
    return {"messages": [AIMessage(content=state.get("answer", ""))]}


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None, nodes: Any = None
) -> CompiledStateGraph:
    """Compile the graph. `nodes` is a module (or namespace) with one function per node;
    the default is `nodes/registry.py`."""
    if nodes is None:
        from assistant.agents.nodes import registry as nodes
    graph = StateGraph(AgentState, context_schema=AgentContext)
    for name in (
        "memory",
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
    graph.add_node("batch_analyst", batch_analyst)
    graph.add_node("research_aggregate", research_aggregate)
    graph.add_node("finish", finish)

    graph.add_edge(START, "memory")
    graph.add_edge("memory", "input_guard")
    graph.add_conditional_edges("input_guard", after_guard, ["supervisor", "response_agent"])
    graph.add_conditional_edges("supervisor", after_supervisor, sorted(set(INTENT_ROUTES.values())))
    graph.add_edge("retrieval_agent", "response_agent")
    graph.add_conditional_edges("research_agent", fan_out, ["batch_analyst", "research_aggregate"])
    graph.add_edge("batch_analyst", "research_aggregate")
    graph.add_edge("research_aggregate", "response_agent")
    graph.add_conditional_edges("tool_agent", after_tool, ["hitl", "response_agent"])
    graph.add_edge("hitl", "tool_agent")
    graph.add_edge("response_agent", "validator")
    graph.add_conditional_edges("validator", after_validator, ["finish", "response_agent"])
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)
