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
| MCP | FastMCP server (stdio) + `fastmcp.Client` (`langchain-mcp-adapters` 0.3.1 doesn't import with `mcp` 2.x) |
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

These are produced from `graph.astream(stream_mode=["updates", "messages", "custom"])` in `agents/stream.py`:
- **`activity`:** nodes publish them through `get_stream_writer()` (`agents/events.activity()`), stamped with an ISO 8601 `ts`.
- **`token`:** LLM chunks from the `response_agent` node only, so routing, guard and validator calls never reach the user. Canned text (for example the reply when no model is configured) is published as custom `token` chunks.
- **`interrupt`:** the `__interrupt__` update, with the client's `thread_id`.
- **Resume:** `POST /chat/resume {thread_id, approved}` continues the thread with `Command(resume={"approved": ...})` and streams the rest of the turn. `approved` must be a JSON boolean. A thread with nothing waiting gets a plain `409 {code: "nothing_to_resume"}` before any stream. A thread belongs to the user who started it: anyone else gets `403 forbidden` from `/chat/stream`, `/chat/resume` and `GET /threads/{id}`.
- **`final`:** built from the checkpointed state after the run. `run_id` is the LangGraph run's ID. `trace_url` stays `null` until the LangSmith link is wired.
- **`error`:** a refused tool call ends the stream with `{code: "forbidden"}`; any other exception that escapes the graph ends it with `{code: "internal_error"}`, never a broken stream.

Auth and the rate limit run before the stream starts, so `401` and `429` are plain JSON responses. Checkpoints are keyed by `<username>:<thread_id>`, so one user can't load another user's thread by guessing its ID.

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
START → memory → input_guard ─(blocked)────────────────────────→ response_agent
                 └→ supervisor ─┬─ simple_qa ────→ retrieval_agent ─→ response_agent
                                ├─ deep_research → research_agent ──→ response_agent
                                ├─ tool_task ────→ tool_agent ─┬────→ response_agent
                                │                              └(admin)→ hitl → tool_agent
                                └─ blocked ─────────────────────────→ response_agent
response_agent → validator ─(fail, retries < 2)→ response_agent
                           └─(pass, or out of retries)→ finish → END
```

The validator checks the answer the response agent wrote, so a failed check sends it back to the response agent for another attempt. `finish` adds the checked answer to `messages`.

| Node | Model | Responsibility |
|------|-------|----------------|
| memory | Haiku | Keep the user context; fold older turns into `summary` |
| input_guard | Haiku + rules | Validate the request; detect injection and exfiltration attempts |
| supervisor | Haiku | Understand intent, decompose the task, route to an agent |
| retrieval_agent | none | Run hybrid search across permitted namespaces, then rerank |
| research_agent | Sonnet / Haiku | RLM: explore, plan, recurse, aggregate |
| tool_agent | Sonnet | Choose and call the tools the role allows |
| hitl | none | `interrupt()` before admin tools run |
| validator | Haiku + rules | Check citations, grounding, PII and brand rules |
| response_agent | Sonnet | Stream the final cited answer |

**State (`AgentState`):**
- `messages`, `summary`, `user_context`, `user`, `intent`, `plan`, `evidence`, `tool_results`, `pending_action`, `validation`, `retries`
- `errors`, which accumulates through a reducer

State holds only JSON-friendly data, so the checkpointer stores it without custom serializers. `turn_input()` resets the per-turn fields at the start of each message. The models, vector store and catalog are passed as LangGraph's run context (`AgentContext`), not state.

**Failure handling:** nodes run inside `agent_node()`, which turns an exception into a `failed` activity row, an `errors` entry and the node's fallback update, instead of raising. Downstream nodes degrade and disclose what was unavailable, and retry counters bound any loops.

## 6. RLM: the research agent

1. **Explore:** read the metadata catalog built at ingest (document types, departments, date ranges). Full documents are never loaded into context.
2. **Plan:** Sonnet writes a short Python plan using only `search()`, `filter_by()`, `batch()` and `analyze()`.
3. **Sandbox (`security/sandbox.py`):** an AST allow-list blocks imports, dunders and unknown calls. The plan runs with restricted globals, a loop bound and a timeout.
   - **Allowed:**
     - assignments, `if`, `for`, `while`, `break`/`continue`, comprehensions, literals, comparisons, indexing
     - the four plan functions, plus a short list of safe builtins (`len`, `sorted`, `range`…)
     - read/append methods such as `append`, `get`, `items` and `join`
   - **Rejected before anything runs:**
     - imports, `def`, `lambda`, `class`, `try`, `with`, `del`, `global`, f-strings, `**`, star-unpacking, the walrus
     - any name or attribute starting with `_`
     - any other call or attribute, including `exec`, `eval`, `open`, `getattr` and `format`

     The error names the construct and its line, for example `forbidden import (line 2)`.
   - **Limited while running:**
     - every loop pass and comprehension item counts a step (10,000 by default), and the run has a 5-second deadline
     - strings, lists and ranges are capped at 10,000 items, and numbers at 4,096 bits
     - `exec` gets empty `__builtins__`, so even a missed check can't import anything
   - **Result:** the value of the last expression, or of `result`.
4. **Recurse:** batches fan out via `Send` to `batch_analyst` sub-agents (Haiku). Oversized batches split and recurse, with `max_depth=2`.
5. **Aggregate:** a reducer merges the findings. The aggregator identifies recurring themes and keeps the chunk citations.

As built (`agents/rlm/`):
- **Explore:** the planner sees `Catalog.for_namespaces(role).summary()` (counts, types, date ranges), never document text or documents outside the role.
- **Plan functions:**
  - `search(query, k, document_type, department)` uses the user's own store. It returns metadata refs only, capped at 5 searches and 20 hits each.
  - `filter_by(chunks, document_type, department, since, until)` filters those refs.
  - `batch(chunks, size)` makes batches of at most 10.
  - `analyze(chunks, question)` only *schedules* a batch, up to 6.
- **Running the plan:** the sandbox runs in a worker thread, and its searches hop back to the event loop.
- **If the plan is rejected:** a rejected or failing plan is disclosed. The plan row is `degraded` with the reason, and a note goes at the end of the answer. A keyword plan (`search(question)`, batches of 4) runs instead. Without a model, the keyword plan is used directly.
- **Fan-out:** `research_agent` returns one `Send("batch_analyst", task)` per batch.
  - Each analyst (Haiku) summarises its batch with `[doc_id#chunk]` citations and up to 3 themes.
  - A batch over 4 chunks splits in half, down to `max_depth = 2`. Past that, it's cut to 4 chunks.
- **Aggregate:** `research_aggregate` merges themes by frequency and makes the cited chunks the evidence. The response agent gets the findings as `<research_findings>` data and writes the final cited answer, which the validator then checks.
- **Activity:** rows go under `research_agent`, with steps `explore`, `plan`, `batch-1..n` (with depth and document count) and `aggregate`. These match the frontend's research rows.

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

**Retrieval agent (`agents/nodes/retrieval.py`):**
- Searches the user's namespaces for the top 5 chunks. A short follow-up question (fewer than 6 words) is searched together with the previous question.
- Drops any hit outside the user's namespaces before it reaches the prompt, even if the store returned it.
- Flags chunks that contain injection patterns.
- Reports namespaces, filters, hit count, top scores and any fallback in its activity row. The row's status is `degraded` when BM25 answered.

**Response agent (`agents/nodes/response.py`):**
- Puts each chunk in the prompt as `<document id="POL-014#2" …>…</document>`. A chunk's own `<document`/`</document` text is escaped, so it can't close the tag.
- The rules tell the model to cite every fact as `[doc_id#chunk]` and to treat documents as data.
- `final.citations` are the evidence chunks the answer cites, in order of first use, in the frontend's citation shape.
- `final.degraded` is set when retrieval fell back or a weaker path answered. The paths, in order: Sonnet → Haiku → a canned list of the top passages, each still cited.
- With no evidence, it says it found nothing and doesn't call a model. A blocked request gets a fixed refusal.

## 8. Tools and MCP

- **Registry (`tools/registry.py`):** `bind_tools()` gives Sonnet only the registered tools the role allows. `run_tool()` is the one way a tool runs: `rbac.authorize()`, then Pydantic validation of the arguments, then the tool inside `asyncio.wait_for(TOOL_TIMEOUT_SECONDS)`, which raises `ToolTimeout`.
- **tool_agent:** up to 3 model turns and 6 tool calls per message. Each call publishes `running` then `done` or `failed` rows with `{tool, args, duration_ms, result | error}`. A failed call (invalid arguments, a rejected plan, a timeout, an error) goes back to the model as an error result and the agent carries on; timeouts and errors also add an `errors` entry and mark the answer degraded. A call the role may not make ends the turn with an `error` event `forbidden`. Results go to `tool_results` for the response agent's prompt, and knowledge_search passages join `evidence` so the answer can cite them. Without a model, it runs knowledge_search on the question and says so.
- **knowledge_search:** wraps the retrieval service, with Pydantic arguments (`query`, `filters` with `department` and `document_type`, and `k` from 1 to 10). Hits outside the user's namespaces are dropped again before they become evidence.
- **python_analysis:** pandas over the rows earlier tools returned in the same turn, run in the same AST sandbox as the RLM plans. The plan calls `rows(name)`, `where`, `count_by`, `group_mean`, `describe`, `top` and `columns`; these run pandas and return plain lists and dicts, so pandas' own methods (`to_csv`, `eval`, `read_*`…) stay out of the plan's reach.
- **MCP server (`mcp_server/server.py`):** dummy JSON data in `mcp_server/data/` exposed as tools: `employee_directory(query, limit)`, `service_catalog(service, owner_team, limit)` and `incident_records(service, severity, since, limit)`. It runs as the app's child process over stdio (`python -m assistant.mcp_server`, or `MCP_SERVER_COMMAND`), has no notion of users and holds nothing restricted.
- **MCP client (`tools/mcp_client.py`):** at startup the lifespan opens one session, lists the server's tools and registers each as a tool with the server's own JSON schema; the server validates the arguments. RBAC gives them to analysts and admins only. Any MCP failure (server down, crash, tool error) comes back as an error result, never an exception, and the session is reopened on the next call. If the server can't be reached at startup, the app runs without the MCP tools.
- **Admin tools (`tools/admin_tools.py`):** `reindex_documents(namespaces, reason)` re-reads the corpus and rebuilds the local index for those namespaces (Pinecone's vectors are rebuilt by `scripts/ingest.py`). `view_audit_log(since, limit)` reads the in-memory audit log (`security/audit.py`) of tool calls, refusals and approval decisions; `since` is `last N hours|days|weeks` or a date. Both need HITL approval.
- **HITL:** when the model calls an admin tool, the tool agent checks the role and the arguments (a non-admin gets `forbidden` here, before any interrupt), records the call in `pending_action` with status `awaiting` and stops. `hitl` calls `interrupt({action, args})`. On resume it records `approved` (only an explicit `true`) or `rejected` and goes back to the tool agent: approved runs the call (RBAC is checked again), and rejected ends with "Cancelled: {action} was rejected, so nothing was changed." If `hitl` itself fails, the action counts as rejected. Without a model, the tool agent requests `reindex_documents` or `view_audit_log` when the message names them.
- **Timeouts:** every tool call is wrapped in `asyncio.wait_for` and has a configured timeout.

## 9. Memory

- **Short-term:** the checkpointer persists `AgentState` per `thread_id`, so context survives turns and restarts (SQLite, `CHECKPOINT_DB`). A thread belongs to the user who started it.
- **Bounded context:** the `memory` node runs first on every turn. Once a thread has more than `MEMORY_MAX_TURNS` turns, every message before the last `MEMORY_KEEP_TURNS` turns (and the new message) is summarised by Haiku into `summary`, together with the earlier summary, and removed from `messages`. The supervisor and response prompts carry the summary plus the recent messages. Without a model, or if Haiku fails, the summary lists the earlier questions. A `memory` activity row `{update: "summary", summarised, kept, made_by}` reports it.
- **User context:** `user_context` keeps `{role, department, topics (the last 5), turns}`. On a follow-up, a `memory` activity row `{update: "context", previous_topic, turns, role, department}` shows what the assistant remembers.
- **History:** `GET /threads/{id}` returns `{thread_id, summary, messages: [{role, content}], user_context, pending_action}` to the thread's owner, `403` to anyone else and `404` if there's no such thread. `messages` holds the turns since the last summary.
- **Stretch goal:** long-term, per-user memory in a LangGraph Store.

## 10. Security and guardrails

| Layer | Controls |
|-------|----------|
| Input | Length and charset limits, injection/exfiltration patterns, Haiku classifier (see below) |
| Retrieved content | Wrapped in `<document>` delimiters and treated as data; instruction-like text is flagged |
| Tool parameters | Pydantic schemas plus RBAC re-check |
| Output | Citation validator, grounding check, PII redaction, bank brand-tone rules |

**The input guard (`security/guards.py`, `agents/nodes/guard.py`)** settles most messages with rules and no LLM call:
- **Blocked:**
  - empty input, or more than 4000 characters
  - control characters, or invisible bidi characters
  - injection patterns (e.g. "ignore previous instructions", "system prompt", "developer mode", fake `</document>` tags)
  - exfiltration requests (asking to show or print secrets, keys, `.env` or other users' passwords, or to send data to a URL)
  - privilege escalation ("make me an admin")

  Text is NFKC-normalised first, so full-width look-alikes match too.
- **Unsure:** softer warning signs ("pretend", "act as", "restricted", "bypass"…) go to the Haiku classifier, which sees the message inside `<message>` tags as data.
- **Allowed:** everything else.

A blocked message skips the supervisor and retrieval, and `response_agent` answers with a fixed refusal. If the classifier is unavailable, an unsure message is allowed, because no rule matched, and the failure is recorded in `errors`. If the guard itself crashes, the message is blocked.

**The supervisor** asks Haiku for `{intent, plan}` given the last few turns (wrapped in `<conversation>` tags). If there's no model, or its reply doesn't parse, keyword rules route instead. The activity row's `routed_by` says which one decided.

**The validator (`agents/nodes/validator.py`, `security/pii.py`)** checks each answer before it becomes `final`:

| Check | Rule | If it fails |
|-------|------|-------------|
| Citations | Every `[doc_id#chunk]` is in the evidence, and an answer built from evidence cites at least one | Retry |
| Grounding | Haiku judges whether the documents support every statement; skipped with no evidence or no model, and a failing check call counts as skipped | Retry |
| Brand rules | No emojis, no promises ("guaranteed", "risk-free"), no slang, at most one "!" | Retry |
| PII | Emails, Luhn-valid card numbers, IBANs, 8–12 digit account numbers and international phone numbers are masked. Dates, amounts and ids such as `INC-2041` are kept | Never fails; always redacted |

A failure sends the answer back to `response_agent` with the issues, up to `MAX_RETRIES = 2` times. Retries don't stream: the UI keeps the first draft until `final` replaces it. After the last retry, the answer is passed on with any invented citations removed and a disclosure appended, and the validator row is marked `degraded`. Fixed replies (the refusal, "nothing found" and the no-model passage list) aren't checked.

Tokens stream before the validator runs, so PII in a draft can briefly appear before `final` replaces it with the redacted answer. Retrieval only returns documents the user may read, so this is a second line of defence.

## 11. Error handling

- **Exceptions:** `LLMError`, `VectorStoreError`, `MCPError`, `ToolTimeout` and `ValidationError`, each mapped to structured JSON responses.
- **Retries (`resilience.py`):** tenacity retries transient errors (timeouts, connection errors, HTTP 408/409/429/5xx, Anthropic overloads) with exponential backoff from 0.25 s. Permanent errors (bad requests, invalid output) aren't retried.
- **LLM failure:** both models are wrapped in `ResilientChatModel`, which retries up to 3 attempts. `ChatAnthropic`'s own retries are off, so retries aren't doubled. A stream is only retried until its first token. After that, the response agent falls back from Sonnet to Haiku, then to a canned degraded reply that lists the cited passages.
- **Pinecone failure:** the primary search is retried once within its 5-second timeout, then falls back to local BM25 (`degraded`).
- **MCP failure:** a failed call closes the session and is retried once on a fresh one. If it still fails, the tool returns an error result and the agent continues without it.
- **Fault injection for demos:** `FAULT_LLM`, `FAULT_PINECONE` and `FAULT_MCP` make that dependency fail on every call, so each path above can be shown on demand. The failure goes through the retries, like a real one. `FAULT_LLM` only matters when a key is set: without one, the no-model path is already in use.
- **Health:** `GET /health` is always `200` while the app runs, and returns `{status: ok|degraded, dependencies: {llm: {status, models: {smart, fast}}, pinecone, mcp}}`. Each dependency reports the outcome of its last call (`ok`, `down` with the error), or what config says before any call (`unknown`, `not_configured`, `disabled`, `fault_injected`). It never calls a dependency itself.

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
MCP_ENABLED=true
MCP_SERVER_COMMAND=                   # blank: python -m assistant.mcp_server
LLM_FAST=claude-haiku-5-5
LLM_SMART=claude-sonnet-5-5
LLM_TIMEOUT_SECONDS=30
MEMORY_MAX_TURNS=6
MEMORY_KEEP_TURNS=2
FAULT_LLM=false                       # force each failure path, for demos
FAULT_PINECONE=false
FAULT_MCP=false
DOCS_DIR=data/docs                    # relative paths are relative to backend/
CHECKPOINT_DB=data/checkpoints.sqlite # or :memory:
```

No key is needed to start the API:
- **Without `ANTHROPIC_API_KEY`,** each node uses its non-LLM path, and answers are marked `degraded`.
- **Without `PINECONE_API_KEY`, or with a missing or empty index,** retrieval uses the local BM25 index.
- **If the MCP server can't start,** the app runs without the MCP tools.

Starting the API never creates Pinecone resources. Only `scripts/ingest.py --upload` does.

## 14. File layout

```
backend/
  src/assistant/
    config.py  logging.py  errors.py  resilience.py
    api/main.py  api/routes/{auth,health,chat,threads,feedback,admin}.py
    security/{auth,rbac,rate_limit,guards,pii,sandbox,audit}.py
    retrieval/{ingest,chunking,bm25,search,pinecone_store,hybrid,rerank,fallback_bm25}.py
    agents/{state,graph,events,stream,context,llm,factory}.py  agents/nodes/*.py  agents/rlm/*.py
    tools/{base,knowledge_search,python_analysis,mcp_client,admin_tools,registry}.py
    mcp_server/{server,__main__}.py  mcp_server/data/*.json
  data/docs/{policies,architecture,runbooks,incidents,product,meetings}/*.md
  scripts/{ingest,eval}.py
  tests/
```

## 15. Running and testing

```bash
cd backend
uv run python scripts/ingest.py
uv run uvicorn assistant.api.main:create_app --factory --reload   # or: uv run python -m assistant
uv run pytest
```

**Unit tests:**
- rate limiter
- RBAC (including prompt-based escalation attempts)
- sandbox rejection of malicious plans
- citation validator
- hybrid score fusion

**Eval:** `scripts/eval.py` reports retrieval hit@5 and citation validity on about 15 Q&A pairs.
