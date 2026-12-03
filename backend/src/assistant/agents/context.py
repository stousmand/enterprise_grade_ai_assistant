"""What every node can use besides the state: models, the store, the catalog.

The graph receives it as LangGraph's run context (`Runtime[AgentContext]`), so
none of it is checkpointed and tests can pass fakes.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from assistant.agents.llm import Models
from assistant.config import Settings
from assistant.retrieval.ingest import Catalog
from assistant.retrieval.search import VectorStore
from assistant.security.audit import AuditLog
from assistant.tools.base import ToolSpec


@dataclass(frozen=True)
class AgentContext:
    settings: Settings
    models: Models | None = None  # None: no API key, so nodes use their non-LLM paths
    store: VectorStore | None = None
    catalog: Catalog | None = None
    tools: Mapping[str, ToolSpec] | None = None  # None: the built-in registry only
    audit: AuditLog = field(default_factory=AuditLog)
