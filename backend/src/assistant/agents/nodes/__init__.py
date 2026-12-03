"""The graph's nodes, one module each, plus the `agent_node` wrapper they share."""

from assistant.agents.nodes.base import NodeFn, agent_node

__all__ = ["NodeFn", "agent_node"]
