# Backend: FastAPI, LangGraph and Retrieval

**Status:** Draft v0.1
**Date:** 2 December 2026

## 1. Purpose

The backend owns every decision the assistant makes:
- authentication and role-based access
- rate limiting and guardrails
- multi-agent orchestration, including the Recursive Language Model (RLM) pattern
- hybrid retrieval and tool execution
- memory and tracing

It exposes an async HTTP API that the Streamlit frontend consumes (see [frontend/frontend.md](../frontend/frontend.md)). The build is broken into tickets in [tasks.md](tasks.md).

## 2. Stack

| Concern | Choice |
|---------|--------|
| Language | Python 3.12, `uv` |
| API | FastAPI, async endpoints, SSE streaming |
| Orchestration | LangGraph (`StateGraph`, `Send`, `interrupt()`) |
| LLM | Anthropic `claude-sonnet-5-5` (research, response), `claude-haiku-5-5` (routing, guards, batch analysis) |
| Vector DB | Pinecone serverless, `dotproduct` index |
| Embeddings / rerank | Pinecone Inference `llama-text-embed-v2`, `bge-reranker-v2-m3` |
| Sparse | BM25 via `pinecone-text` |
| Memory | LangGraph `AsyncSqliteSaver` |
| MCP | FastMCP server (stdio) + `langchain-mcp-adapters` |
| Validation / config | Pydantic, `pydantic-settings` |
| Resilience | `tenacity`, `asyncio.wait_for` |
| Logging / tracing | `structlog` (JSON), LangSmith |
| Tests | pytest, pytest-asyncio |

## 3. API

| Method | Path | Roles | Description |
|--------|------|-------|-------------|
| POST | `/auth/login` | public | Verify credentials and return a JWT with the role |
| POST | `/chat/stream` | all | Run the graph for a message on a `thread_id`; stream SSE events |
| POST | `/chat/resume` | all | Resume an interrupted thread with an approve/reject decision |
| POST | `/feedback` | all | Send thumbs up/down plus a comment to LangSmith for a `run_id` |
| GET | `/threads/{id}` | owner | Return conversation history from the checkpointer |
| GET | `/health` | public | Liveness, plus dependency status (LLM, Pinecone, MCP) |

Every request gets a `request_id`. It is returned in the response headers and attached to logs and LangSmith metadata.

### SSE event contract
| Event | Payload |
|-------|---------|
| `token` | `{text}` |
| `activity` | `{node, status: running\|done\|failed\|degraded, detail, ts}` |
| `interrupt` | `{action, args, thread_id}` |
| `final` | `{answer, citations[], run_id, trace_url, degraded}` |
| `error` | `{code, message, retry_after?}` |

These are produced from `graph.astream(stream_mode=["updates", "messages", "custom"])`. Nodes publish `activity` events through `get_stream_writer()`.

## 4. Authentication, RBAC and rate limiting

- **Authentication:** hardcoded users with bcrypt hashes; HS256 JWT carrying `sub`, `role` and `exp` (valid for `JWT_EXPIRE_MINUTES`).
- **Roles and tools:**

| Tool | Viewer | Analyst | Admin |
|------|:-:|:-:|:-:|
| knowledge_search | ✓ | ✓ | ✓ |
| python_analysis | | ✓ | ✓ |
| MCP: employee_directory, service_catalog, incident_records | | ✓ | ✓ |
| Admin: reindex_documents, view_audit_log (needs HITL approval) | | | ✓ |

- **Document access:** each role maps to the Pinecone namespaces it may query:

| Role | Namespaces |
|------|------------|
| Viewer | `public`, `internal` |
| Analyst | `public`, `internal`, `confidential` |
| Admin | `public`, `internal`, `confidential`, `restricted` |

- **Enforcement has two layers.** The registry binds only the allowed tools to the LLM, and each tool re-checks `rbac.authorize()` at execution time. The role comes from the verified JWT and is never writable by the LLM.
- **Rate limiting:** an in-memory token bucket per user, with capacity and refill rate set per role in config. When exceeded it returns `429` with `Retry-After`.

## 5. Agent graph

```
START → input_guard → supervisor ─┬─ simple_qa ────→ retrieval_agent ─┐
                                  ├─ deep_research → research_agent (RLM)
                                  ├─ tool_task ───→ tool_agent ─(admin)→ hitl ─┤
                                  └─ blocked ──────────────────────────→ response_agent
                     agent output → validator ─(fail, retries<2)→ back to producing agent
                                             └─(pass)→ response_agent → END
```

| Node | Model | Responsibility |
|------|-------|----------------|
| input_guard | Haiku + rules | Validate the request; detect injection and exfiltration attempts |
| supervisor | Haiku | Understand intent, decompose the task, route to an agent |
| retrieval_agent | none | Run hybrid search across permitted namespaces, then rerank |
| research_agent | Sonnet / Haiku | RLM: explore, plan, recurse, aggregate |
| tool_agent | Sonnet | Choose and call the tools the role allows |
| hitl | none | `interrupt()` before admin tools run |
| validator | Haiku + rules | Check citations, grounding, PII and brand rules |
| response_agent | Sonnet | Stream the final cited answer |

**State (`AgentState`):**
- `messages`, `user`, `intent`, `plan`, `evidence`, `tool_results`, `validation`, `summary`, `retries`
- `errors`, which accumulates through a reducer

**Failure handling:** nodes record errors in state instead of raising. Downstream nodes degrade and disclose what was unavailable, and retry counters bound any loops.

## 6. RLM: the research agent

1. **Explore:** read the metadata catalog built at ingest (document types, departments, date ranges). Full documents are never loaded into context.
2. **Plan:** Sonnet writes a short Python plan using only `search()`, `filter_by()`, `batch()` and `analyze()`.
3. **Sandbox:** an AST allow-list blocks imports, dunders and unknown calls. The plan runs with restricted globals, a loop bound and a timeout.
4. **Recurse:** batches fan out via `Send` to `batch_analyst` sub-agents (Haiku). Oversized batches split and recurse, with `max_depth=2`.
5. **Aggregate:** a reducer merges the findings. The aggregator identifies recurring themes and keeps the chunk citations.

## 7. Retrieval

- **Ingest (`scripts/ingest.py`):**
  1. Parse markdown with YAML front-matter.
  2. Chunk by heading, about 800 tokens with overlap.
  3. Embed dense vectors and BM25-encode sparse vectors.
  4. Upsert to the namespace that matches the document's `access_level`.
  5. Build the metadata catalog.
- **Metadata:** `doc_id`, `title`, `department`, `document_type`, `access_level`, `created_date`, `chunk_index`, `source_path`.
- **Query:**
  1. Embed the query and encode it as sparse.
  2. Apply α-weighted hybrid scaling.
  3. Query the permitted namespaces in parallel with `asyncio.gather`, with metadata filters.
  4. Merge results, rerank, and take the top-k.
- **Fallback:** a local BM25 index over the same corpus is used when Pinecone is unavailable. The response is marked `degraded`.

## 8. Tools and MCP

- **knowledge_search:** wraps the retrieval service, with Pydantic arguments (`query`, `filters`, `k`).
- **python_analysis:** pandas over retrieved or MCP data, run in the same AST sandbox as the RLM plans.
- **MCP server (`mcp_server/server.py`):** dummy JSON data exposed as tools: employee directory, service catalog, incident records.
- **Admin tools:** `reindex_documents` and `view_audit_log`. Both require HITL approval.
- **Timeouts:** every tool call is wrapped in `asyncio.wait_for` and has a configured timeout.

## 9. Memory

- **Short-term:** the checkpointer persists `AgentState` per `thread_id`, so context survives turns and restarts.
- **Bounded context:** after N turns, older messages are summarized into `summary`.
- **User context:** role, department and recent topics are kept in state and shown as memory updates.
- **Stretch goal:** long-term, per-user memory in a LangGraph Store.

## 10. Security and guardrails

| Layer | Controls |
|-------|----------|
| Input | Length and charset limits, injection/exfiltration patterns, Haiku classifier |
| Retrieved content | Wrapped in `<document>` delimiters and treated as data; instruction-like text is flagged |
| Tool parameters | Pydantic schemas plus RBAC re-check |
| Output | Citation validator, grounding check, PII redaction, bank brand-tone rules |

## 11. Error handling

- **Exceptions:** `LLMError`, `VectorStoreError`, `MCPError`, `ToolTimeout` and `ValidationError`, each mapped to structured JSON responses.
- **LLM failure:** retry, then fall back from Sonnet to Haiku, then return a canned degraded reply.
- **Pinecone failure:** fall back to local BM25.
- **MCP failure:** the tool returns an error result and the agent continues without it.
- **Fault injection for demos:** `FAULT_PINECONE`, `FAULT_LLM`, `FAULT_MCP`.

## 12. Observability

- LangSmith traces every conversation, node transition, tool call and retrieval step. Metadata on each run: `user`, `role`, `thread_id`, `request_id`.
- `@traceable` on the retrieval, rerank, sandbox and guard functions.
- `structlog` JSON logs carry the same identifiers, so logs and traces can be matched.

## 13. Configuration (`.env`)

```
ANTHROPIC_API_KEY=
PINECONE_API_KEY=
PINECONE_INDEX=bank-kb
LANGSMITH_API_KEY=
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=enterprise-ai-assistant
JWT_SECRET=
JWT_EXPIRE_MINUTES=60
HYBRID_ALPHA=0.6
RATE_LIMIT_VIEWER=10/60   # capacity/refill seconds
RATE_LIMIT_ANALYST=20/60
RATE_LIMIT_ADMIN=40/60
TOOL_TIMEOUT_SECONDS=15
```

## 14. File layout

```
backend/
  src/assistant/
    config.py  logging.py  errors.py
    api/main.py  api/routes/{auth,chat,feedback,admin}.py
    security/{auth,rbac,rate_limit,guards,pii,sandbox}.py
    retrieval/{ingest,chunking,bm25,search,pinecone_store,hybrid,rerank,fallback_bm25}.py
    agents/{state,graph}.py  agents/nodes/*.py  agents/rlm/*.py
    tools/{knowledge_search,python_analysis,mcp_client,admin_tools,registry}.py
    mcp_server/server.py  mcp_server/data/*.json
  data/docs/{policies,architecture,runbooks,incidents,product,meetings}/*.md
  scripts/{ingest,eval}.py
  tests/
```

## 15. Running and testing

```bash
cd backend
uv run python scripts/ingest.py
uv run uvicorn assistant.api.main:app --reload
uv run pytest
```

**Unit tests:**
- rate limiter
- RBAC (including prompt-based escalation attempts)
- sandbox rejection of malicious plans
- citation validator
- hybrid score fusion

**Eval:** `scripts/eval.py` reports retrieval hit@5 and citation validity on about 15 Q&A pairs.
