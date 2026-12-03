"""Build the real `ChatAgent` from settings (used by the app's lifespan).

Nothing here needs a key: without `ANTHROPIC_API_KEY` the nodes use their
non-LLM paths, and without `PINECONE_API_KEY` retrieval uses the local BM25
index (marked degraded).
"""

from langgraph.checkpoint.base import BaseCheckpointSaver

from assistant.agents.context import AgentContext
from assistant.agents.graph import build_graph
from assistant.agents.llm import build_models
from assistant.agents.stream import ChatAgent
from assistant.config import Settings
from assistant.retrieval.fallback_bm25 import build_vector_store
from assistant.retrieval.ingest import ingest


def build_chat_agent(settings: Settings, checkpointer: BaseCheckpointSaver) -> ChatAgent:
    corpus = ingest(settings.docs_dir)
    store = build_vector_store(settings, corpus.chunks) if corpus.chunks else None
    context = AgentContext(
        settings=settings, models=build_models(settings), store=store, catalog=corpus.catalog
    )
    return ChatAgent(build_graph(checkpointer), context)
