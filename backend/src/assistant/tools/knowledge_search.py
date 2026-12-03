"""`knowledge_search`: the retrieval service as a tool (spec §8).

The store only ever searches the user's own namespaces; the results are checked
again here, as the retrieval agent does, before they become evidence.
"""

from pydantic import BaseModel, ConfigDict, Field

from assistant.agents.nodes.retrieval import evidence_item
from assistant.retrieval.ingest import DocumentType
from assistant.security.rbac import namespaces_for
from assistant.tools.base import ToolContext, ToolOutput, ToolSpec

MAX_K = 10


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    department: str | None = Field(default=None, max_length=100)
    document_type: DocumentType | None = None


class KnowledgeSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=500, description="What to search for")
    filters: SearchFilters | None = None
    k: int = Field(default=5, ge=1, le=MAX_K, description="How many passages to return")


async def knowledge_search(context: ToolContext, args: KnowledgeSearchArgs) -> ToolOutput:
    if context.store is None:
        raise RuntimeError("no document store is configured")
    filters = args.filters.model_dump(exclude_none=True) if args.filters else {}
    result = await context.store.search(
        args.query, context.user, top_k=args.k, filters=filters or None
    )
    allowed = set(namespaces_for(context.user))
    evidence = [evidence_item(hit) for hit in result.hits if hit.chunk.access_level in allowed]
    refs = [
        {key: item[key] for key in ("id", "title", "department", "document_type", "created_date")}
        for item in evidence
    ]
    noun = "passage" if len(evidence) == 1 else "passages"
    summary = f"{len(evidence)} {noun} found" + (" (keyword fallback)" if result.degraded else "")
    return ToolOutput(summary=summary, data=refs, evidence=evidence)


SPEC = ToolSpec(
    name="knowledge_search",
    description=(
        "Search the bank's internal documents (policies, architecture, runbooks, incidents, "
        "product notes, meetings). Returns passages the answer can cite."
    ),
    args=KnowledgeSearchArgs,
    run=knowledge_search,
)
