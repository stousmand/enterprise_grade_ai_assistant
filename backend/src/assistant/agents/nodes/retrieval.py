"""`retrieval_agent`: hybrid search over the user's namespaces, recorded as evidence.

The store already limits the search to `namespaces_for(user)`. This node checks
again before anything reaches the prompt, flags instruction-like text inside
documents (spec §10), and reports the search in its activity row.
"""

from typing import Any

import structlog
from langchain_core.messages import HumanMessage
from langgraph.runtime import Runtime

from assistant.agents.context import AgentContext
from assistant.agents.events import activity
from assistant.agents.nodes.base import agent_node
from assistant.agents.state import AgentState, last_question, user_of
from assistant.retrieval.search import SearchHit
from assistant.security.guards import find_injection
from assistant.security.rbac import namespaces_for

log = structlog.get_logger(__name__)

TOP_K = 5
EXCERPT_CHARS = 300
FOLLOW_UP_WORDS = 6  # shorter questions are searched together with the previous one


def excerpt(text: str, limit: int = EXCERPT_CHARS) -> str:
    """The start of a chunk, cut at a word boundary."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + "…"


def evidence_item(hit: SearchHit) -> dict[str, Any]:
    """One retrieved chunk as JSON-friendly state: what the prompt and citations need."""
    chunk = hit.chunk
    return {
        "id": chunk.id,
        "doc_id": chunk.doc_id,
        "chunk_index": chunk.chunk_index,
        "title": chunk.title,
        "department": chunk.department,
        "document_type": chunk.document_type,
        "access_level": chunk.access_level,
        "created_date": chunk.created_date.isoformat(),
        "text": chunk.text,
        "score": round(hit.score, 4),
        "flagged": find_injection(chunk.text),
    }


def search_query(state: AgentState) -> str:
    """The latest question; a short follow-up also carries the previous question."""
    questions = [m.text for m in state.get("messages", []) if isinstance(m, HumanMessage)]
    query = last_question(state)
    if len(questions) > 1 and len(query.split()) < FOLLOW_UP_WORDS:
        return f"{questions[-2]} {query}"
    return query


def _scores(hits: list[SearchHit]) -> dict[str, float]:
    if not hits:
        return {}
    top = hits[0]
    scores = {"rerank": round(top.score, 2)}
    if top.retrieval_score is not None:
        scores["retrieval"] = round(top.retrieval_score, 2)
    return scores


def _no_store(state: AgentState) -> dict[str, Any]:
    return {"evidence": [], "degraded": True}


@agent_node("retrieval_agent", fallback=_no_store)
async def retrieval_agent(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    user = user_of(state)
    namespaces = list(namespaces_for(user))
    query = search_query(state)
    filters: dict[str, Any] = {}
    activity("retrieval_agent", "running", query=query, namespaces=namespaces)

    store = runtime.context.store
    if store is None:
        raise RuntimeError("no document store is configured")
    result = await store.search(query, user, top_k=TOP_K, filters=filters or None)

    allowed = [hit for hit in result.hits if hit.chunk.access_level in namespaces]
    if len(allowed) < len(result.hits):
        log.warning("retrieval_hits_dropped", dropped=len(result.hits) - len(allowed))
    evidence = [evidence_item(hit) for hit in allowed]
    flagged = [item["id"] for item in evidence if item["flagged"]]
    if flagged:
        log.warning("retrieval_flagged_instructions", chunks=flagged)

    detail: dict[str, Any] = {
        "namespaces": result.namespaces or namespaces,
        "filters": filters or "none",
        "hits": len(evidence),
        "scores": _scores(allowed),
    }
    if flagged:
        detail["flagged"] = flagged
    if result.degraded:
        detail.update(fallback="bm25", reason="Vector database unavailable")
    activity("retrieval_agent", "degraded" if result.degraded else "done", **detail)
    return {"evidence": evidence, "degraded": result.degraded}
