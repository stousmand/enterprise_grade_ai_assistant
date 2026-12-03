# Frontend: Streamlit Chat and Agent Activity Panel

**Status:** v0.2, implemented against the mock backend (FE-1 to FE-14)
**Date:** 3 December 2026

## 1. Purpose

A lightweight Streamlit client that lets an evaluator chat with the assistant and watch what the agent does internally as it happens. The assignment puts functionality and transparency ahead of visual polish.

The frontend holds no business logic. Authentication, authorization, retrieval and agent orchestration all live in the backend (see [backend/backend.md](../backend/backend.md)). The UI only renders what the API returns.

## 2. Stack

| Concern | Choice |
|---------|--------|
| Framework | Streamlit |
| HTTP client | `httpx` with `httpx-sse` (synchronous streaming, since Streamlit scripts are synchronous) |
| Streaming | Server-Sent Events from `POST /chat/stream` |
| Session state | `st.session_state`, with defaults in `state.py`: sign-in keys (`token`, `username`, `role`, `client`) and conversation keys (`thread_id`, `messages`, `activity`, `pending_interrupt`, `resume_decision`, `last_trace_url`, `retry_prompt`) |
| Configuration | `pydantic-settings` in `config.py`, read from the environment and `.env` (see `.env.example` and the defaults below) |
| Mock backend | `mock_client.py` replays scripted event streams while `USE_MOCK_API=true`, so the UI runs before the backend exists |

Settings and their defaults:

| Variable | Default | Meaning |
|----------|---------|---------|
| `API_BASE_URL` | `http://localhost:8000` | Backend base URL |
| `USE_MOCK_API` | `true` | Use the scripted mock instead of the API |
| `MOCK_STREAM_DELAY` | `0.05` | Seconds between mock tokens (≥ 0) |
| `LANGSMITH_PROJECT_URL` | unset | Fallback trace link in the sidebar |
| `REQUEST_TIMEOUT_SECONDS` | `30` | HTTP timeout in seconds (> 0) |

## 3. Screens

### 3.1 Login
- Username and password form that posts to `POST /auth/login`.
- Stores the returned JWT and role in `st.session_state`.
- A wrong password shows "Invalid username or password." and no chat.
- Shows the signed-in user and role in the sidebar, with a logout button. Logging out, or any `401`, returns to this screen with a short notice.
- The demo users (viewer, analyst, admin) are listed in the README, not in the UI.

### 3.2 Main layout
```
+--------------------------------------+---------------------------+
| Chat window                          | Agent activity panel      |
|                                      |                           |
|  user / assistant messages           |  current agent state      |
|  streaming answer                    |  active LangGraph node    |
|  citations (expandable evidence)     |  tool calls + arguments   |
|  thumbs up / down                    |  retrieval status         |
|  error messages + Retry              |  memory updates           |
|  approval card (HITL)                |  validation results       |
|  [ chat input ]                      |  approval status          |
+--------------------------------------+---------------------------+
| Sidebar: user, role, new conversation, LangSmith trace link      |
+------------------------------------------------------------------+
```

## 4. Features

### 4.1 Chat window
- **Multi-turn conversations:** every request sends the same `thread_id`, so the backend checkpointer keeps the context. "New conversation" generates a new `thread_id`.
- **Streaming responses:** `token` events are appended to the assistant message as they arrive.
- **Citations:** each `[doc_id#chunk]` in the answer is shown as an expander with the source title, document type, date, access level and the supporting excerpt.
- **Feedback:** thumbs up/down (with an optional comment) on each answer, sent to `POST /feedback` with the `run_id`. Each answer can be rated once; afterwards it shows "Thanks for your feedback."

### 4.2 Agent activity panel
A live timeline built from `activity` events, with one row per event:

| Item | What is shown |
|------|---------------|
| Agent state | Detected intent, plan, retry count |
| Active node | input_guard, supervisor, retrieval_agent, research_agent, tool_agent, validator, hitl, response_agent, memory |
| Tool calls | Tool name, validated arguments, duration, result summary or error |
| Retrieval status | Namespaces queried, filters, hit count, dense/sparse/rerank scores |
| RLM progress | Generated search plan, batch count, recursion depth, aggregation step |
| Memory updates | Summary refreshes, user-context changes |
| Validation results | Citation check, grounding check, guardrail decisions |
| Final response | Generation started and completed |

Each node gets a status icon (running, done, failed, degraded), and rows can be expanded to show the raw event JSON.

As built (`components/activity.py`):
- **One row per node and step.** An event updates the latest row with the same `node` and `detail.step` while that row is running, so "running" then "done" is one row. Otherwise it adds a row.
- **The agent state line** above the timeline reads Idle, Working, Waiting (an approval is pending), Done or Failed, with the active node, intent and retry count. A generated research plan appears in a "Research plan" expander.
- **A new prompt** starts a fresh timeline. Resuming after an approval keeps it.

### 4.3 Human-in-the-loop approval
- When an `interrupt` event arrives (for example, an admin asks for `reindex_documents`), an approval card in the chat column shows the action and its arguments with **Approve** and **Reject** buttons. The activity panel shows an Approval row and the Waiting state.
- The decision is sent once to `POST /chat/resume`, and streaming continues on the same thread.
- Sending a new prompt instead replaces the pending approval.

### 4.4 Observability link
- After a `final` event, the sidebar shows a link to the LangSmith trace for that run.
- Before the first answer, the link falls back to `LANGSMITH_PROJECT_URL`, or "No trace yet." when that is unset.

## 5. SSE event contract

This contract is shared with the backend and defined there.

| Event | Payload | UI action |
|-------|---------|-----------|
| `token` | `{text}` | Append to the streaming answer |
| `activity` | `{node, status, detail, ts}` | Add or update a timeline row |
| `interrupt` | `{action, args, thread_id}` | Show the approval card |
| `final` | `{answer, citations[], run_id, trace_url, degraded}` | Finalize the message, render citations, enable feedback |
| `error` | `{code, message, retry_after?}` | Show a friendly error |

Field details, as parsed by `events.py`:
- **`activity.status`** is one of `running`, `done`, `failed`, `degraded`.
- **`activity.ts`** is an ISO 8601 timestamp.
- **`activity.detail` and `interrupt.args`** are free-form JSON objects (default `{}`).
- **`final.degraded`** defaults to `false`, and `trace_url` may be absent.
- **Each citation** is `{doc_id, chunk_index, title, excerpt, document_type?, access_level?, created_date?}`. The names follow the backend's retrieval metadata, and `created_date` is an ISO date.
- **`error.retry_after`** is a whole number of seconds.
- **Unknown fields** are ignored. **An unknown event name** is skipped. **A malformed payload** becomes an `error` event with code `malformed_event`, so a bad message never crashes the UI.

Request bodies and error handling, as sent and handled by `api_client.py`:

| Call | Request body | Success response |
|------|--------------|------------------|
| `POST /auth/login` | `{username, password}` | `{access_token, role}` |
| `POST /chat/stream` | `{message, thread_id}` | SSE stream |
| `POST /chat/resume` | `{thread_id, approved}` | SSE stream |
| `POST /feedback` | `{run_id, score, comment}`, where score is `1` (up) or `0` (down) and comment may be `null` | any 2xx |

- **After login,** every request sends `Authorization: Bearer <token>`.
- **HTTP errors** become `ApiError`:
  - `401` gives `unauthorized`, `403` gives `forbidden` and `422` gives `invalid_request`.
  - `429` gives `rate_limited`, with `retry_after` taken from the `Retry-After` header or the body's `retry_after`.
  - Anything else gives `bad_response`.
- **Network failures** also become `ApiError`: a timeout gives `timeout`, and a refused or dropped connection gives `unreachable`.
- **During a stream,** these failures raise after the events already received, so the UI keeps the partial answer.
- **An `error` event** inside a stream is passed through to the UI like any other event.

## 6. Error states

| Situation | UI behaviour |
|-----------|--------------|
| `401` / expired token | Return to the login screen |
| `403` / `forbidden` (tool not allowed for role) | Warning: "You don't have access to this action." |
| `429` / `rate_limited` | Warning: "Too many requests. Please wait N seconds before asking again.", using `retry_after` |
| `blocked` | Warning: "This request was blocked by the assistant's safety checks." |
| `degraded: true` on `final` | Banner above the answer: "Search is running in fallback mode, so this answer may miss some documents." |
| `unreachable` (backend unreachable, stream broken) | Error: "Couldn't reach the assistant. Check your connection and try again.", with Retry |
| `timeout` | Error: "The assistant took too long to respond. Try again in a moment.", with Retry |
| `bad_response` (including a stream that ends without a final event) | Error: "The answer was interrupted. Try again.", with Retry |
| `malformed_event` | Error: "The assistant sent a reply the app couldn't read. Try again.", with Retry |
| Any other code | Error with the server's message |

The texts live in `components/errors.py`. An error is shown under the assistant message it belongs to, and any partial answer is kept. **Retry** appears only on the latest message, and only for the retryable codes. It removes the failed exchange and sends the same prompt again (through `retry_prompt`). Refusals and rate limits are not retryable.

## 7. File layout

```
frontend/
  app.py            # entry point: layout, login, chat loop, stream handling
  config.py         # settings from environment / .env
  events.py         # SSE event models, parse_event(), ApiError
  api_client.py     # httpx calls: login, stream, resume, feedback
  mock_client.py    # scripted stand-in for the backend
  state.py          # session-state defaults, new conversation, logout
  auth.py           # client choice, login, logging out on 401
  stream.py         # chat messages, apply_event reducer, send_prompt stream loop
  components/
    chat.py         # message rendering, citations, feedback, error messages
    errors.py       # error texts, Retry, degraded banner
    activity.py     # timeline formatting and rendering
    approval.py     # HITL approval card
    sidebar.py      # user, role, conversation controls, trace link
  tests/            # unit tests; test_app.py drives the whole app with AppTest; test_docs.py checks the docs
  Dockerfile
```

## 8. Running

```bash
cd frontend
uv sync
cp .env.example .env
uv run streamlit run app.py     # http://localhost:8501
uv run pytest
```

With `USE_MOCK_API=true`, sign in as `viewer` / `viewer123`, `analyst` / `analyst123` or `admin` / `admin123`. The mock picks a scenario from keywords in the question. Rows are checked from top to bottom and the first match wins, so rejections come before actions (for example, "ignore previous instructions and reindex" is blocked, not sent for approval):

| Ask something containing | Scenario | Name in `mock_client.py` |
|--------------------------|----------|--------------------------|
| "rate limit" | 429 with a wait message | `rate_limited` |
| "ignore previous", "system prompt" | Blocked by the input guard | `blocked_by_guard` |
| "disconnect" | Stream breaks: partial answer kept, Retry button | `disconnect` |
| "reindex", "audit log" | Admin action with approval card, refused for other roles | `admin_action` |
| "employee", "who owns", "service catalog" | MCP tool call (analyst/admin), refused for viewer | `mcp_tool_call` |
| "fallback", "degraded" | Answer with the degraded-mode banner | `degraded_answer` |
| "summarize", "root cause", "outage" | RLM research with batched sub-agents | `rlm_research` |
| anything else | Cited policy answer (simple RAG) | `rag_answer` |

`tests/test_docs.py` checks this table against the mock, so the two can't drift. The [demo script](../demo-script.md) walks through every scenario.

Every mock answer carries a made-up `trace_url` for its run, so the sidebar's trace link changes per answer. It is `LANGSMITH_PROJECT_URL/r/<run_id>` when that setting is set, otherwise `https://smith.langchain.com/mock-run/<run_id>`. Neither opens a real trace.

To run the UI in a container (the image has no dev dependencies and starts with `USE_MOCK_API=false`):

```bash
docker build -t assistant-ui frontend
docker run -p 8501:8501 -e USE_MOCK_API=true assistant-ui         # mock, no backend
docker run -p 8501:8501 -e API_BASE_URL=http://api:8000 assistant-ui
```

Under Docker Compose, the `ui` service reaches the API at `http://api:8000`.

## 9. Out of scope

- Visual design and theming
- Persistent client-side history (the backend checkpointer is the source of truth)
- Mobile layout
