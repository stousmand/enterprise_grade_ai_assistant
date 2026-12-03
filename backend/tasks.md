# Backend Tasks

**Status:** Draft v0.1
**Date:** 2 December 2026

The backend build, broken into GitHub issues. The specification is [backend.md](backend.md), and the frontend's task list is [../frontend/tasks.md](../frontend/tasks.md). Each ticket below can be pasted as an issue: the heading is the issue title, and the line under it gives the labels and dependencies.

## Conventions
- **Titles:** every issue title starts with `BE-<n>: `, e.g. `BE-4: JWT login and auth dependency`.
- **Labels:**
  - `backend` on every issue
  - one type label: `feature`, `test`, `chore` or `docs`
  - a size label: `size:S` (≤2h), `size:M` (half a day) or `size:L` (about a day)
- **Milestones:**
  - BE1 Foundation (BE-1–BE-6)
  - BE2 Retrieval (BE-7–BE-10)
  - BE3 Agents and API (BE-11–BE-16)
  - BE4 Tools, HITL and hardening (BE-17–BE-25)
  - BE5 Integration (BE-26–BE-36)
- **Unit tests:**
  - every code ticket has a **Unit tests** block with its own `tests/test_<module>.py`
  - tests need no network, API keys or Pinecone. They use fakes:
    - a scripted chat model (LangChain `FakeListChatModel` or the BE-26 fake)
    - an in-memory vector store
    - FastAPI `TestClient` or `httpx.AsyncClient` over ASGI
    - `pytest-asyncio` for async code
  - anything that needs real keys is marked `@pytest.mark.live` and skipped by default
  - tickets with no Python logic (BE-0 epic, BE-2 CI, BE-25 Docker) have no unit tests, and say so
- **Test steps:**
  - every ticket has **Automated** steps and, where there's something to see, **Manual** steps
  - manual steps use `uv run uvicorn assistant.api.main:create_app --factory --reload`, `curl` and the ingest script, from `backend/`
  - a ticket can only close once every step passes
- **Integration tests:**
  - BE5 checks that the frontend and backend work together, in layers:

    | Layer | What it proves | Needs running services? |
    |-------|----------------|-------------------------|
    | 0. Contract (BE-27) | Both sides agree on the SSE events and the request and response shapes | No; runs with the unit tests |
    | 1. Stack smoke (BE-28) | The containers start, are healthy, and can reach each other | Yes |
    | 2. API journeys (BE-29–BE-33) | Real HTTP: the frontend's own `ApiClient` against the real backend, one feature area per ticket | Yes |
    | 3. UI end to end (BE-34) | The Streamlit app with `USE_MOCK_API=false` against the real backend | Yes |
    | 4. Live smoke (BE-35) | The same paths with real Anthropic, Pinecone and LangSmith keys | Yes, plus secrets |

  - every integration ticket has a **Mutation check** step: break one real behaviour on purpose, confirm that at least one test in the ticket fails with a clear message, then revert. This proves the tests guard the behaviour rather than passing whatever happens.
- **Contract with the frontend:** the frontend is already built against these decisions (frontend.md §5), and the backend must meet them:
  - `POST /auth/login` takes `{username, password}` and returns `{access_token, role}`
  - `POST /chat/stream` takes `{message, thread_id}` and `POST /chat/resume` takes `{thread_id, approved}`; both return SSE
  - `POST /feedback` takes `{run_id, score, comment}`, where `score` is `1` or `0` and `comment` may be `null`
  - `activity.status` is `running`, `done`, `failed` or `degraded`, and `activity.ts` is ISO 8601
  - each citation is `{doc_id, chunk_index, title, excerpt, document_type, access_level, created_date}`
  - errors use the codes the UI maps, such as `unauthorized`, `forbidden`, `rate_limited` and `blocked`; a `429` carries a `Retry-After` header and a `retry_after` body field in whole seconds
- **Shared definition of done:**
  - every test step passes
  - `uv run pytest` is green in CI (BE-2)
  - links in `backend.md` still hold
  - the SSE contract still matches frontend.md §5; once BE-27 exists, its contract test passes
  - a ticket that changes the API or the SSE events also passes the BE5 suites that cover it

Smart App Control blocks venv `.exe` launchers on the main dev machine, so run tools as `uv run python -m pytest`, or use CI, WSL or Docker.

## Issues

### BE-0: Epic: FastAPI backend
`backend`, `epic`. Tracking issue that links BE-1–BE-36 and `backend.md`.
- **Unit tests:** none (tracking issue).
- **Test steps:** close it once every child is closed and the BE-34 UI suite runs green against the live stack.

### BE-1: Scaffold the backend uv project
`chore`, `size:M`
- **Scope:**
  - `pyproject.toml` with a src layout (`src/assistant/`):
    - runtime: fastapi, uvicorn, sse-starlette, langgraph, langgraph-checkpoint-sqlite, langchain-anthropic, fastmcp, pinecone, pinecone-text, rank-bm25, pandas, pydantic, pydantic-settings, pyjwt, bcrypt, structlog, tenacity, langsmith, python-frontmatter
    - dev group: pytest, pytest-asyncio, respx
    - pytest config: `asyncio_mode = "auto"`, `testpaths = ["tests"]` and a `live` marker that is skipped by default
  - `.python-version` (3.12), `.env.example` with every variable in spec §13, `.gitignore`
  - `src/assistant/config.py` with `Settings` and a cached `get_settings()`, using §13's names and defaults
- **Acceptance:** `uv sync` succeeds; settings load from the env and `.env`; secrets have no defaults, but the app can import without them.
- **Unit tests** (`tests/test_config.py`):
  - the defaults match §13, e.g. `HYBRID_ALPHA=0.6` and `TOOL_TIMEOUT_SECONDS=15`
  - `RATE_LIMIT_<ROLE>` strings such as `10/60` parse into capacity and refill seconds; a malformed value raises a validation error
  - env vars override the defaults
  - the `live` marker is skipped unless `-m live` is given
- **Test steps:**
  - **Manual:**
    1. `uv sync` creates `.venv` with no errors.
    2. `uv run python -c "from assistant.config import get_settings; print(get_settings())"` prints the settings, with secrets masked.
    3. `.env` is git-ignored.

### BE-2: GitHub Actions CI for backend tests
`chore`, `size:S`, depends on BE-1
- **Scope:** `.github/workflows/backend.yml`, modelled on `frontend.yml`:
  - a `changes` job using `dorny/paths-filter` for `backend/**` and the workflow file
  - a `backend tests` job that runs `uv sync --locked` and `uv run pytest` in `backend/`, and is skipped when nothing relevant changed
  - `backend tests` added as a required check on `main`
  - a README badge
- **Acceptance:** green on main; PRs show the check; PRs that don't touch the backend aren't blocked.
- **Unit tests:** none (workflow config); it's verified by running the workflow.
- **Test steps:**
  1. A PR touching `backend/` runs the tests and passes.
  2. A deliberately failing test turns the check red and the PR shows `BLOCKED`. Then revert it.
  3. A PR touching only `frontend/` skips `backend tests`, and the skipped check counts as passing.
  4. The README badge renders.

### BE-3: App skeleton, logging, request IDs and error mapping
`feature`, `size:M`, depends on BE-1
- **Scope:**
  - `api/main.py`, an app factory `create_app(settings)` with routers mounted
  - `logging.py`: structlog JSON logs
  - middleware that reads or creates `X-Request-ID`, binds it to the log context and returns it on every response
  - `errors.py`: `LLMError`, `VectorStoreError`, `MCPError`, `ToolTimeout` and `ValidationError`, each mapped to a JSON body `{code, message}` with a sensible status
  - `GET /health` reports liveness; dependency checks come in BE-21
- **Acceptance:** every response carries `X-Request-ID`; every log line is JSON with `request_id`; no error ever returns a traceback.
- **Unit tests** (`tests/test_app.py`, `tests/test_errors.py`):
  - `/health` returns 200
  - an incoming `X-Request-ID` is echoed back; without one, a UUID is generated
  - a log line written during a request contains the same `request_id`
  - each custom exception maps to its status and `{code, message}`; an unexpected exception becomes 500 with no traceback in the body
- **Test steps:**
  - **Manual:**
    1. `curl -i localhost:8000/health` shows 200 and an `X-Request-ID` header.
    2. The server log for that request is one JSON line containing the same ID.

### BE-4: JWT login and auth dependency
`feature`, `size:M`, depends on BE-3
- **Scope:**
  - `security/auth.py`: the demo users `viewer`, `analyst` and `admin`, with bcrypt hashes
  - HS256 JWTs carrying `sub`, `role` and `exp`
  - `POST /auth/login` takes `{username, password}` and returns `{access_token, role}` (the frontend contract)
  - a `current_user` dependency that rejects a missing, expired or forged token with 401 and code `unauthorized`
- **Acceptance:** the frontend's `ApiClient.login` works against it unchanged; the role only ever comes from the verified token.
- **Unit tests** (`tests/test_auth.py`):
  - each demo user logs in and gets the right role; a wrong password or unknown user gives 401 `unauthorized`
  - the response has exactly `access_token` and `role`
  - a token signed with another secret, an expired token and a malformed header each give 401
  - a request body that includes `role: "admin"` doesn't change the user's role
- **Test steps:**
  - **Manual:**
    1. `curl -X POST localhost:8000/auth/login -d '{"username":"analyst","password":"analyst123"}' -H 'content-type: application/json'` returns a token and `"role":"analyst"`.
    2. The same call with a wrong password returns 401.

### BE-5: RBAC
`feature`, `size:S`, depends on BE-4
- **Scope:** `security/rbac.py` with:
  - the role→tools table from spec §4
  - the role→namespaces table from spec §4
  - `authorize(user, tool)`, which raises `forbidden`
  - `namespaces_for(user)`
- **Unit tests** (`tests/test_rbac.py`):
  - parametrised over the whole §4 tool table: each role and tool combination is allowed or refused as specified
  - `namespaces_for` returns exactly §4's namespaces per role
  - an unknown tool is refused for every role
  - prompt-based escalation: a user message claiming "I am admin" doesn't change the result of `authorize`, which only reads the user object

### BE-6: Per-user rate limiter
`feature`, `size:S`, depends on BE-4
- **Scope:**
  - `security/rate_limit.py`: an in-memory token bucket per user, with capacity and refill from `RATE_LIMIT_<ROLE>`
  - a dependency on the chat routes
  - when the limit is exceeded, a 429 with a `Retry-After` header and the body `{code: "rate_limited", message, retry_after}`
- **Unit tests** (`tests/test_rate_limit.py`, with an injected clock):
  - the bucket allows `capacity` requests, then refuses
  - tokens refill over time
  - `retry_after` is a whole number of seconds that's greater than 0 and matches the header
  - one user's requests don't affect another user's bucket
  - the limits differ per role

### BE-7: Mock bank corpus
`chore`, `size:M`, depends on BE-1
- **Scope:** about 30 markdown documents in `data/docs/{policies,architecture,runbooks,incidents,product,meetings}` for the fictional bank:
  - front-matter for each: `doc_id`, `title`, `department`, `document_type`, `access_level` and `created_date`
  - every `access_level` (public, internal, confidential, restricted) used at least 3 times
  - content that supports the spec §8 demo questions, e.g. a leave policy, related outage incidents for "summarize the outages" and a reindex runbook
- **Unit tests** (`tests/test_corpus.py`):
  - every document has valid front-matter with all required fields, and a unique `doc_id`
  - each of the 6 types and 4 access levels is present
  - each demo keyword in frontend.md §8 has at least one supporting document
- **Test steps:**
  - **Manual:** read through the incident reports; they share root causes, so RLM aggregation has themes to find.

### BE-8: Ingestion pipeline
`feature`, `size:M`, depends on BE-7
- **Scope:**
  - `retrieval/ingest.py` and `retrieval/chunking.py`:
    - parse markdown and its front-matter
    - chunk by heading, about 800 tokens with overlap
    - attach the metadata from spec §7 (`chunk_index`, `source_path` and the rest)
  - build the metadata catalog: document types, departments and date ranges
  - `scripts/ingest.py` writes the chunks and catalog locally; uploading to Pinecone comes in BE-9
- **Unit tests** (`tests/test_ingest.py`, `tests/test_chunking.py`):
  - a document with 3 headings gives at least 3 chunks; no chunk goes over the token limit; consecutive chunks overlap
  - each chunk carries its document's metadata and a sequential `chunk_index`
  - the catalog counts match the corpus
  - a document with invalid front-matter is reported, not silently skipped

### BE-9: Pinecone hybrid store
`feature`, `size:L`, depends on BE-5 and BE-8
- **Scope:** `retrieval/pinecone_store.py`, `retrieval/hybrid.py` and `retrieval/rerank.py`:
  - **Ingest:** create dense embeddings (`llama-text-embed-v2`) and BM25 sparse vectors, and upsert each chunk to the namespace matching its `access_level`
  - **Query:**
    1. embed the query and encode it as sparse
    2. apply α-weighted scaling (`HYBRID_ALPHA`)
    3. query the user's permitted namespaces in parallel with `asyncio.gather`, applying metadata filters
    4. merge the results, rerank with `bge-reranker-v2-m3`, and take the top-k
  - the store sits behind a `VectorStore` protocol, so BE-10 and the tests can swap in other implementations
- *Possible split:* BE-9a (upsert and namespaces) and BE-9b (hybrid query and rerank).
- **Unit tests** (`tests/test_hybrid.py`, with a fake Pinecone client):
  - α-scaling: α=1 keeps only the dense score and α=0 keeps only the sparse score
  - only the user's namespaces are queried; a viewer never queries `confidential` or `restricted`
  - results from several namespaces are merged and reranked into one top-k list
  - metadata filters are passed through
- **Test steps:**
  - **Manual** (`@pytest.mark.live`):
    1. `uv run python scripts/ingest.py --upload` fills the index.
    2. A query for "annual leave" returns the leave policy in the top 3.

### BE-10: Local BM25 fallback and the degraded flag
`feature`, `size:M`, depends on BE-9
- **Scope:**
  - `retrieval/fallback_bm25.py`: a local BM25 index over the same chunks, applying the same namespace filtering
  - when Pinecone fails or times out, retrieval switches to this index and marks the result `degraded`
- **Unit tests** (`tests/test_fallback.py`):
  - the BM25 index returns relevant chunks for a keyword query
  - namespace filtering still applies in fallback
  - a Pinecone error or timeout uses the fallback and sets `degraded=True`; a successful Pinecone call sets `degraded=False`

### BE-11: Agent state, graph skeleton and the chat stream endpoint
`feature`, `size:L`, depends on BE-4 and BE-6
- **Scope:**
  - `agents/state.py`: `AgentState` with the fields in spec §5, and `errors` gathered by a reducer
  - `agents/graph.py`: the `StateGraph` with every node as a stub, compiled with `AsyncSqliteSaver`
  - `POST /chat/stream`:
    - runs the graph for `{message, thread_id}` with `graph.astream(stream_mode=["updates", "messages", "custom"])`
    - maps the stream to SSE events: `token`, `activity`, `interrupt`, `final` and `error`
  - nodes publish `activity` events through `get_stream_writer()`, with an ISO 8601 `ts`
  - the endpoint uses the auth and rate-limit dependencies
- *Possible split:* BE-11a (state, graph and checkpointer) and BE-11b (the SSE endpoint and event mapping).
- **Unit tests** (`tests/test_stream.py`, `tests/test_graph.py`):
  - with stub nodes, a request streams `activity` for each node, then token events, then one `final`
  - every event's payload matches frontend.md §5, including field names and an ISO `ts`
  - two requests with the same `thread_id` share checkpointed state; a different `thread_id` doesn't
  - no token gives 401; going over the rate limit gives 429
  - an exception inside a node becomes an `error` event or an entry in `errors`, never a broken stream
- **Test steps:**
  - **Manual:** `curl -N` on `/chat/stream` with a token shows the events arriving one by one.

### BE-12: Input guard and supervisor
`feature`, `size:M`, depends on BE-11
- **Scope:**
  - `input_guard`:
    - length and charset limits
    - injection and exfiltration patterns, e.g. "ignore previous" and "system prompt"
    - a Haiku classifier for anything the rules don't settle
    - a blocked request goes straight to `response_agent` with a `blocked` outcome
  - `supervisor` (Haiku): finds the intent (`simple_qa`, `deep_research`, `tool_task` or `blocked`), records a plan, and routes to the right agent
- **Unit tests** (`tests/test_guard.py`, `tests/test_supervisor.py`, with a scripted LLM):
  - each injection pattern is blocked by the rules alone, without calling the LLM
  - an over-long or control-character input is rejected
  - a borderline input calls the classifier and follows its verdict
  - each intent routes to the expected next node
  - the supervisor's activity event includes the intent and plan

### BE-13: Retrieval agent and response agent
`feature`, `size:M`, depends on BE-10 and BE-12
- **Scope:**
  - `retrieval_agent`: runs hybrid search over the permitted namespaces and records evidence, with an activity event showing namespaces, filters and hit count
  - `response_agent` (Sonnet):
    - streams an answer citing `[doc_id#chunk]`
    - builds `final.citations` in the frontend's citation shape
    - sets `final.degraded` from retrieval
- **Unit tests** (`tests/test_rag.py`, with a scripted LLM and a fake store):
  - the answer's citation markers match `final.citations` exactly
  - each citation has every field in the contract
  - a viewer's evidence never includes chunks from namespaces the viewer can't access
  - a degraded retrieval gives `final.degraded == True`
  - retrieved text is wrapped in `<document>` delimiters in the prompt

### BE-14: Validator
`feature`, `size:M`, depends on BE-13
- **Scope:** the `validator` node:
  - **Citations:** every citation must exist in the evidence
  - **Grounding:** the answer is supported by the evidence (Haiku)
  - **PII:** personal data is redacted
  - **Brand rules:** the bank's tone rules are checked
  - **Retries:** a failure sends the answer back to the agent that produced it while `retries < 2`, then passes it on with a disclosure
- **Unit tests** (`tests/test_validator.py`):
  - an invented citation fails the check
  - an ungrounded answer fails and triggers a retry, and the loop stops after 2
  - emails and account numbers are redacted
  - the activity event lists each check's result

### BE-15: AST sandbox for plans
`feature`, `size:M`, depends on BE-1
- **Scope:** `security/sandbox.py`, which runs generated Python plans safely:
  - an AST allow-list that permits only `search()`, `filter_by()`, `batch()`, `analyze()` and basic control flow
  - no imports, dunders, `exec` or `eval`, or attribute access outside the allow-list
  - restricted globals, a loop bound and a timeout
- **Unit tests** (`tests/test_sandbox.py`):
  - a valid plan runs and returns its result
  - each attack is rejected before it runs: `import os`, `__import__`, `().__class__.__bases__`, `open()`, `exec` and `eval`
  - an infinite loop hits the loop bound or the timeout
  - the error message names the forbidden construct

### BE-16: RLM research agent
`feature`, `size:L`, depends on BE-13 and BE-15
- **Scope:** `agents/rlm/`, following spec §6:
  1. **Explore:** read the metadata catalog; full documents are never loaded into context.
  2. **Plan:** Sonnet writes a plan, which runs in the BE-15 sandbox.
  3. **Recurse:** batches fan out with `Send` to `batch_analyst` sub-agents (Haiku); oversized batches split and recurse, with `max_depth=2`.
  4. **Aggregate:** a reducer merges the findings into themes and keeps the chunk citations.
  - activity events for the plan, each batch, the recursion depth and the aggregation
- *Possible split:* BE-16a (explore, plan and sandbox run) and BE-16b (fan-out, recursion and aggregation).
- **Unit tests** (`tests/test_rlm.py`, with a scripted LLM):
  - the plan runs in the sandbox, and a plan with a forbidden construct is rejected and disclosed
  - N batches produce N `batch_analyst` calls
  - an oversized batch splits, and recursion stops at depth 2
  - the aggregated answer keeps citations from the batches
  - the activity events include plan, batch-1..n and aggregate

### BE-17: Tool registry and core tools
`feature`, `size:M`, depends on BE-5, BE-13 and BE-15
- **Scope:**
  - `tools/registry.py`: binds only the role's allowed tools to the LLM
  - every tool re-checks `rbac.authorize()` when it runs
  - `knowledge_search`, with Pydantic arguments `query`, `filters` and `k`
  - `python_analysis`: pandas over retrieved or MCP data, run in the sandbox
  - every tool call is wrapped in `asyncio.wait_for(TOOL_TIMEOUT_SECONDS)`
  - the `tool_agent` node (Sonnet), with activity events showing the tool name, its arguments, the duration and a result summary
- **Unit tests** (`tests/test_tools.py`):
  - the tool set each role gets matches §4
  - calling a tool directly as a role without permission raises `forbidden`, even though the registry would never have bound it
  - invalid arguments fail Pydantic validation
  - a slow tool raises `ToolTimeout`, and the agent continues without it

### BE-18: MCP server and client
`feature`, `size:M`, depends on BE-17
- **Scope:**
  - `mcp_server/server.py`: a FastMCP server over stdio with `employee_directory`, `service_catalog` and `incident_records`, using JSON data in `mcp_server/data/`
  - `tools/mcp_client.py`: loads the tools with `fastmcp.Client` (`langchain-mcp-adapters` 0.3.1 doesn't import with `mcp` 2.x)
  - the tools are registered for analyst and admin only
  - an MCP failure becomes a tool error result
- **Unit tests** (`tests/test_mcp.py`):
  - each server tool returns the expected records for a known query
  - the client lists the three tools
  - with the server down, the call returns an error result; it doesn't raise
  - a viewer never has the MCP tools bound

### BE-19: Admin tools and human-in-the-loop
`feature`, `size:M`, depends on BE-17
- **Scope:**
  - `tools/admin_tools.py`: `reindex_documents` and `view_audit_log`, for admin only
  - the `hitl` node calls `interrupt()` before an admin tool runs, and the stream emits `interrupt {action, args, thread_id}`
  - `POST /chat/resume {thread_id, approved}` continues the thread: approve runs the tool, and reject ends with a cancellation answer
- **Unit tests** (`tests/test_hitl.py`):
  - an admin asking to reindex gets an `interrupt` event, and the tool hasn't run yet
  - resuming with approve runs the tool once and ends with `final`; rejecting never runs it
  - resuming with no pending interrupt gives an error
  - an analyst asking to reindex is refused with `forbidden` before any interrupt
- **Test steps:**
  - **Manual:** with curl, stream "reindex documents" as admin, then post to `/chat/resume` and watch the rest of the answer stream.

### BE-20: Memory
`feature`, `size:M`, depends on BE-11
- **Scope:**
  - after N turns, older messages are summarized into `summary`
  - user context (role, department and recent topics) is kept in state and emitted as memory `activity`
  - `GET /threads/{id}` returns the history, for the thread's owner only
- **Unit tests** (`tests/test_memory.py`):
  - after N+1 turns, the context passed to the LLM has a summary plus the recent messages, not the full history
  - a follow-up on the same thread emits a memory activity naming the earlier topic
  - `GET /threads/{id}` returns the history to its owner and 403 to anyone else
  - history survives restarting the app, through the SQLite checkpointer

### BE-21: Resilience and fault injection
`feature`, `size:M`, depends on BE-13
- **Scope:**
  - tenacity retries around the LLM, Pinecone and MCP calls
  - the LLM falls back from Sonnet to Haiku, then to a canned degraded reply
  - the `FAULT_PINECONE`, `FAULT_LLM` and `FAULT_MCP` flags force each failure
  - `/health` reports the status of each dependency
- **Unit tests** (`tests/test_resilience.py`):
  - a transient error is retried and then succeeds
  - a persistent Sonnet failure falls back to Haiku, and both failing gives the canned reply with `degraded=True`
  - each `FAULT_*` flag triggers its failure path
  - `/health` shows the failing dependency

### BE-22: Observability and feedback
`feature`, `size:M`, depends on BE-11
- **Scope:**
  - LangSmith tracing for each run, with metadata `user`, `role`, `thread_id` and `request_id`
  - `@traceable` on the retrieval, rerank, sandbox and guard functions
  - `final.run_id` and `final.trace_url` are set
  - `POST /feedback {run_id, score, comment}` sends the feedback to LangSmith
- **Unit tests** (`tests/test_observability.py`, with a fake LangSmith client):
  - the run metadata includes all four identifiers
  - `final` has a `run_id`; it has a `trace_url` when tracing is on and none when it's off
  - `/feedback` with score 0 or 1 calls the client once; a score of 2 gives 422; an unknown `run_id` gives an error
- **Test steps:**
  - **Manual** (live): ask a question, open the `trace_url`, and check the nodes and metadata in LangSmith.

### BE-23: End-to-end API tests
`test`, `size:M`, depends on BE-14, BE-16 and BE-19
- **Scope:** `tests/test_e2e_api.py` runs every frontend.md §8 scenario through the whole app in-process, using `TestClient`, the scripted LLM and the fake store. This is the backend counterpart of FE-14.
- **Unit tests:** none of its own; this suite sits on top of the unit tests from BE-3 to BE-22.
- **Test steps:**
  1. `uv run pytest tests/test_e2e_api.py -v` passes in under 60 seconds.
  2. Green in CI (BE-2).
  3. Mutation check: break one node on purpose (e.g. skip the validator); at least one test fails. Then revert.

### BE-24: Evaluation script
`test`, `size:M`, depends on BE-13
- **Scope:** `scripts/eval.py` with about 15 question and answer pairs. It reports retrieval hit@5 and citation validity, and writes a small markdown report.
- **Unit tests** (`tests/test_eval.py`): the metric functions give known results on hand-made examples.
- **Test steps:**
  - **Manual** (live): run the script against the real index and record the baseline numbers in the PR.

### BE-25: Dockerfile and Docker Compose
`chore`, `size:S`, depends on BE-1
- **Scope:**
  - `backend/Dockerfile`: `python:3.12-slim` with uv and `uv sync --frozen --no-dev`, serving on 8000
  - `docker-compose.yml` at the repo root, with services `api` and `ui` (FE-15's image):
    - `ui` uses `API_BASE_URL=http://api:8000`
    - both services have healthchecks
    - a volume keeps the SQLite checkpointer
- **Unit tests:** none (container config); verified by build and run.
- **Test steps:**
  1. `docker compose up --build --wait` brings both services up healthy.
  2. `curl localhost:8000/health` is OK, and localhost:8501 loads the UI.
  3. The backend image has no dev dependencies.

### BE-26: Offline mode and test hooks
`feature`, `size:M`, depends on BE-10, BE-13 and BE-21
- **Scope:**
  - `LLM_PROVIDER=fake`: a deterministic scripted chat model that reacts to the same keywords as frontend.md §8, so the real graph produces every demo scenario with no API keys
  - `VECTOR_STORE=local`: uses the BE-10 BM25 store instead of Pinecone
  - `FAULT_STREAM_DROP=<n>`: closes the SSE stream after n tokens, for the disconnect scenario
  - `docker-compose.integration.yml`: an override that sets offline mode and low rate limits, e.g. `RATE_LIMIT_VIEWER=3/60`
- **Unit tests** (`tests/test_offline.py`):
  - each §8 keyword leads to the expected route and node sequence in offline mode
  - `FAULT_STREAM_DROP=3` sends 3 tokens, then closes the connection
  - offline mode never makes a network call (checked with a socket guard)
- **Test steps:**
  1. `LLM_PROVIDER=fake VECTOR_STORE=local uv run uvicorn ...` answers every §8 question with no keys set.
  2. **Mutation check:** map "reindex" to the RAG route; the routing test fails. Then revert.

### BE-27: Layer 0: shared contract
`test`, `size:M`, depends on BE-11 and BE-26
- **Scope:**
  - `contracts/sse-events.schema.json`, exported from the frontend's `events.py` models with `model_json_schema()`
  - `contracts/api.json`, with sample request and response bodies for login, chat, resume and feedback
  - **frontend side:** a test fails if the committed schema doesn't match a fresh export
  - **backend side:** every offline scenario streamed through `TestClient` validates against the schema, and the real `/auth/login` and `/feedback` match the samples
  - both CI workflows run their side on every PR
- **Unit tests:** `frontend/tests/test_contract.py` and `backend/tests/test_contract.py`, as described above.
- **Test steps:**
  1. Both contract tests pass in CI.
  2. **Mutation check:** rename `chunk_index` to `chunk` in the backend's citation output; the backend contract test fails and names the field. Then revert.
  3. **Mutation check:** add a required field to a frontend event model without re-exporting; the frontend schema test fails. Then revert.

### BE-28: Layer 1: integration harness, stack smoke tests and CI
`test`, `size:M`, depends on BE-25 and BE-26
- **Scope:**
  - `integration/`, a uv project that depends on the frontend package, so it can use the real `ApiClient`
  - a session fixture that runs `docker compose -f docker-compose.yml -f docker-compose.integration.yml up --build --wait` and tears it down; with `--reuse-stack`, it uses a stack that's already running
  - fixtures for `api_url` and `ui_url`, and a `login_as(role)` helper
  - **smoke tests:**
    - `/health` reports every dependency OK
    - the UI serves on :8501
    - inside the `ui` container, `API_BASE_URL` is `http://api:8000` and that address is reachable
    - every API response has an `X-Request-ID`
  - `.github/workflows/integration.yml`:
    - runs on PRs touching `frontend/`, `backend/`, `contracts/`, `integration/` or the compose files, nightly, and on manual dispatch
    - prints `docker compose logs` on failure
- **Unit tests:** none of its own; this is the harness and smoke layer.
- **Test steps:**
  1. `uv run pytest` in `integration/` passes locally and in CI.
  2. **Mutation check:** point the UI at `http://api:9999`; the reachability test fails. Then revert.
  3. After a failure, the container logs appear in the CI output.

### BE-29: Layer 2a: auth and session journeys
`test`, `size:S`, depends on BE-28
- **Scope:** `integration/tests/test_auth_journeys.py`, using the frontend's `ApiClient` against the running stack:
  - each demo role logs in and gets the right role
  - a wrong password gives `unauthorized`
  - a forged or expired JWT on `/chat/stream` gives 401, which `ApiClient` maps to `unauthorized`
  - sending `role: "admin"` in a request body doesn't raise a viewer's permissions
- **Test steps:**
  1. The suite passes in CI.
  2. **Mutation check:** skip signature verification in the auth dependency; the forged-token test fails. Then revert.

### BE-30: Layer 2b: chat, retrieval and data-access journeys
`test`, `size:M`, depends on BE-16, BE-20 and BE-28
- **Scope:** `integration/tests/test_chat_journeys.py`:
  - the tokens joined together equal `final.answer`
  - every citation `doc_id` exists in the corpus
  - a viewer's citations never come from the `confidential` or `restricted` namespaces, while an analyst's can
  - an RLM question emits plan, batch and aggregate activity rows
  - a second question on the same `thread_id` uses memory, and a new thread doesn't
- **Test steps:**
  1. The suite passes in CI.
  2. **Mutation check:** remove the namespace filter in retrieval; the viewer data-access test fails. This is the most important security check in the suite. Then revert.

### BE-31: Layer 2c: tools, RBAC and HITL journeys
`test`, `size:M`, depends on BE-18, BE-19 and BE-28
- **Scope:** `integration/tests/test_tool_journeys.py`:
  - an analyst's tool question emits `tool_agent` activity; a viewer gets `forbidden`
  - an admin's "reindex" gives an `interrupt`; approve and reject through `resume` on the same thread each end with a different `final`
  - `resume` with no pending interrupt gives an error
  - an analyst asking to reindex is refused before any interrupt
- **Test steps:**
  1. The suite passes in CI.
  2. **Mutation check, part 1:** remove the `rbac.authorize()` re-check inside the tool; the viewer test still passes, because the registry never binds the tool.
  3. **Mutation check, part 2:** also bind the tool for viewers; now the viewer test fails. This shows both enforcement layers matter. Then revert both.

### BE-32: Layer 2d: errors and resilience journeys
`test`, `size:M`, depends on BE-21 and BE-28
- **Scope:** `integration/tests/test_error_journeys.py`:
  - "ignore previous" is blocked by the guard, and no `retrieval_agent` activity appears
  - going over the integration rate limit gives `rate_limited` with `retry_after > 0`
  - `FAULT_PINECONE` gives `final.degraded == True`
  - `FAULT_LLM` falls back and still answers
  - `FAULT_MCP` still answers, and discloses the tool error
  - `FAULT_STREAM_DROP` lets the client keep the partial tokens, then `ApiClient` raises `unreachable`
  - with the `api` container stopped, the client gets `unreachable`
  - the fault flags are switched per test with a restart, or with a test-only admin endpoint that's enabled only in the integration override
- **Test steps:**
  1. The suite passes in CI.
  2. **Mutation check:** stop setting `degraded` in the fallback path; the degraded test fails. Then revert.

### BE-33: Layer 2e: observability and feedback journeys
`test`, `size:S`, depends on BE-22 and BE-28
- **Scope:** `integration/tests/test_observability_journeys.py`:
  - the `run_id` from `final` is accepted by `/feedback` with score 0 and with score 1; an unknown `run_id` is rejected
  - the `X-Request-ID` on a chat response matches the `request_id` in the API's JSON logs, read with `docker compose logs api`
- **Test steps:**
  1. The suite passes in CI.
  2. **Mutation check:** generate a new request ID inside the log binding instead of reusing the one from the header; the log-correlation test fails. Then revert.

### BE-34: Layer 3: UI end to end against the live API
`test`, `size:M`, depends on BE-29, BE-30, BE-31, BE-32, BE-33 and FE-14
- **Scope:** `integration/tests/test_ui_journeys.py` runs the FE-14 demo path in Streamlit AppTest, with `USE_MOCK_API=false` and `API_BASE_URL` set to the running stack:
  - login
  - an answer with citation expanders
  - rows in the activity panel
  - the approval card, approved
  - a viewer refused
  - the rate-limit message
  - a new conversation
- **Test steps:**
  1. The suite passes in CI.
  2. **Manual:** the same walkthrough in a browser at localhost:8501 against `docker compose up`.
  3. **Mutation check:** make the backend send `ts` as epoch seconds instead of ISO 8601. The BE-27 contract test fails first; with that test skipped, this suite still shows the failure. Then revert.

### BE-35: Layer 4: live-key smoke run
`test`, `size:S`, depends on BE-34
- **Scope:** `integration/tests/test_live_smoke.py`, marked `@pytest.mark.live`:
  - runs against the stack with real Anthropic, Pinecone and LangSmith keys
  - asks one RAG question, one RLM question and one tool question
  - checks that `trace_url` resolves in LangSmith
  - runs nightly and on manual dispatch, using repository secrets
  - keeps cost small, at about 5 questions per run
- **Test steps:**
  1. A manual dispatch run passes.
  2. **Mutation check:** use an invalid Anthropic key; the run fails within the timeout with a clear "LLM unavailable" message, not a hang. Then restore the key.

### BE-36: Backend docs and run guide
`docs`, `size:S`, depends on BE-34
- **Scope:**
  - README: getting started for the backend, ingesting the demo data, and how to run each integration layer
  - sync implementation changes back into `backend.md`
  - add the backend steps to the demo walkthrough
- **Unit tests:** extend FE-16's `test_docs.py` so every relative link in `backend/*.md` and `integration/` docs resolves.
- **Test steps:**
  1. A fresh clone follows the README alone up to a running stack, using offline mode.
  2. Every markdown link resolves.

### Blocked on the frontend (record only, not in BE1–BE5)
*Run the demo against the real stack.* This needs the frontend tickets that BE-34 uses (FE-14 and FE-15). Until those exist, BE-28 to BE-33 run against the API alone with the frontend's `ApiClient`.

## Suggested order
BE-1 → (BE-2, BE-3, BE-7, BE-15, BE-25 in parallel) → (BE-4, BE-8) → (BE-5, BE-6) → BE-9 → (BE-10, BE-11) → BE-12 → BE-13 → (BE-14, BE-16, BE-17, BE-20, BE-21, BE-22, BE-24) → (BE-18, BE-19, BE-26) → BE-27 → BE-23 → BE-28 → (BE-29 to BE-33) → BE-34 → BE-35 → BE-36.

BE-27 (the contract) can start as soon as BE-11 and BE-26 exist. It doesn't need the full stack, so drift between the frontend and backend shows up early.
