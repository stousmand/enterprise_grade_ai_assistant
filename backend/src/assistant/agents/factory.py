"""Build the real `ChatAgent` from settings (used by the app's lifespan).

Nothing here needs a key: without `ANTHROPIC_API_KEY` the nodes use their
non-LLM paths, and without `PINECONE_API_KEY` retrieval uses the local BM25
index (marked degraded).
"""

from collections.abc import Sequence

from langgraph.checkpoint.base import BaseCheckpointSaver

from assistant.agents.context import AgentContext
from assistant.agents.graph import build_graph
from assistant.agents.llm import build_models
from assistant.agents.stream import ChatAgent
from assistant.config import Settings
from assistant.resilience import Health
from assistant.retrieval.fallback_bm25 import build_vector_store
from assistant.retrieval.ingest import ingest
from assistant.tools.base import ToolSpec
from assistant.tools.registry import REGISTRY


def build_chat_agent(
    settings: Settings,
    checkpointer: BaseCheckpointSaver,
    extra_tools: Sequence[ToolSpec] = (),
    health: Health | None = None,
) -> ChatAgent:
    """`extra_tools` are the MCP server's tools, loaded by the app's lifespan; the models
    and the store report to `health`."""
    corpus = ingest(settings.docs_dir)
    store = build_vector_store(settings, corpus.chunks, health) if corpus.chunks else None
    tools = {**{spec.name: spec for spec in extra_tools}, **REGISTRY}
    context = AgentContext(
        settings=settings,
        models=build_models(settings, health),
        store=store,
        catalog=corpus.catalog,
        tools=tools,
    )
    return ChatAgent(build_graph(checkpointer), context)
