# Frontend Tasks

**Status:** Draft v0.1
**Date:** 2 December 2026

The frontend build, broken into GitHub issues. The specification is [frontend.md](frontend.md). Each ticket below can be pasted as an issue: the heading is the issue title, and the line under it gives the labels and dependencies.

## Conventions
- **Titles:** every issue title starts with `FE-<n>: `, e.g. `FE-3: SSE event models and parser`.
- **Labels:**
  - `frontend` on every issue
  - one type label: `feature`, `test`, `chore` or `docs`
  - a size label: `size:S` (≤2h), `size:M` (half a day) or `size:L` (about a day)
- **Milestones:**
  - M1 Foundation (FE-1–FE-6, with FE-5 split into FE-5a and FE-5b)
  - M2 Chat (FE-7–FE-10)
  - M3 Transparency (FE-11–FE-12)
  - M4 Hardening and delivery (FE-13–FE-16)
- **Unit tests:**
  - every code ticket (FE-1, FE-3 to FE-13, including FE-5a and FE-5b) has a **Unit tests** block with its own `tests/test_<module>.py`
  - these exercise pure functions or fake clients with no Streamlit runtime, so they're fast and deterministic
  - UI tickets keep their logic in small pure helpers (e.g. `apply_event`, `error_text`, `trace_link`) so the logic is unit-testable and the Streamlit code stays thin
  - AppTest UI tests are listed separately as **UI tests**
  - tickets with no Python logic (FE-0 epic, FE-2 CI, FE-15 Docker) have no unit tests, and say so; FE-14 is itself the integration suite
- **Test steps:**
  - every ticket has **Automated** steps (unit and UI tests) and, where there's UI, **Manual** steps
  - manual steps run against the mock: `USE_MOCK_API=true`, then `uv run streamlit run app.py`, signing in as viewer, analyst or admin
  - a ticket can only close once every step passes
- **Shared definition of done:**
  - every test step passes
  - `uv run pytest` is green in CI (FE-2)
  - no business logic in the UI
  - links in `frontend.md` still hold

Smart App Control blocks Python locally, so pytest runs in CI, WSL or Docker.

## Issues

### FE-0: Epic: Streamlit frontend
`frontend`, `epic`. Tracking issue that links FE-1–FE-16 and `frontend.md`.
- **Unit tests:** none (tracking issue).
- **Test steps:** close it once every child is closed and the FE-16 demo walkthrough runs end to end.

### FE-1: Scaffold the frontend uv project
`chore`, `size:S`
- **Scope:**
  - `pyproject.toml`: streamlit, httpx, httpx-sse, pydantic, pydantic-settings; dev group pytest and respx; `package=false`; pytest `pythonpath`
  - `.python-version` (3.12), `.env.example`, `.gitignore`
  - `config.py` with `Settings` and a cached `get_settings()`
- **Acceptance:** `uv sync` succeeds; settings load from the env and `.env`; defaults match spec §2.
- **Test steps:**
  - **Unit tests** (`tests/test_config.py`):
    - the defaults match spec §2
    - env vars override the defaults (monkeypatch `API_BASE_URL`, `USE_MOCK_API=false`)
    - an invalid `REQUEST_TIMEOUT_SECONDS` raises a validation error
  - **Manual:**
    1. `uv sync` creates `.venv` with no errors.
    2. `uv run python -c "from config import get_settings; print(get_settings())"` prints the settings.
    3. `.env` is git-ignored.

### FE-2: GitHub Actions CI for frontend tests
`chore`, `size:S`, depends on FE-1
- **Scope:** `.github/workflows/frontend.yml` runs `uv sync` and `uv run pytest` in `frontend/` on push and PR (path filter `frontend/**`); README badge.
- **Acceptance:** green on main; PRs show the check.
- **Unit tests:** none (workflow config); it's verified by running the workflow.
- **Test steps:**
  1. Push a branch with a trivial passing test; the workflow runs and passes.
  2. Add a deliberately failing test; the check turns red and blocks the PR. Then revert it.
  3. A change outside `frontend/` doesn't trigger the workflow.
  4. The README badge renders.

### FE-3: SSE event models and parser
`feature`, `size:S`, depends on FE-1
- **Scope:** `events.py` with models for `token`, `activity`, `interrupt`, `final`, `error`, and `Citation`; `parse_event(name, data)`; `ApiError`.
- **Acceptance:**
  - every event type in spec §5 parses
  - an unknown event is ignored
  - malformed input becomes an `error` event, not an exception
- **Unit tests** (`tests/test_events.py`):
  - parametrised valid payload for each of the 5 event types → the right model, with fields intact
  - `final` with 2 citations → a list of 2 `Citation`; with `degraded` missing → `False`
  - `activity` with an unknown status → `error(code="malformed_event")`
  - invalid JSON string → `error(code="malformed_event")`
  - unknown event name (`ping`) → `None`
  - `ApiError.from_event` keeps `retry_after`

### FE-4: HTTP API client
`feature`, `size:M`, depends on FE-3
- **Scope:** `api_client.py` with `login`, `stream_chat(message, thread_id)`, `resume(thread_id, approved)`, `send_feedback(run_id, score, comment)`, all behind a shared client protocol.
- **Acceptance:**
  - 401, 403, 422 and 429 map to `ApiError`
  - timeouts and connection errors map to `timeout` and `unreachable`
  - the bearer token is sent
- **Unit tests** (`tests/test_api_client.py`, HTTP mocked with respx):
  - login 200 → a session with token and role; login 401 → `ApiError(code="unauthorized")`
  - SSE stream of token, activity and final → the parsed events in order; an unknown event is skipped
  - the request includes `Authorization: Bearer <token>`, and its body includes `message` and `thread_id`
  - 429 with `Retry-After: 12` header → `retry_after == 12`; 429 with a JSON body `retry_after` → also parsed
  - 403 and 422 → `forbidden` and `invalid_request`
  - `httpx.ConnectError` → `unreachable`; `httpx.ReadTimeout` → `timeout`
  - `resume` posts `{thread_id, approved}`; `send_feedback` posts `{run_id, score, comment}`

### FE-5a: Mock backend client: core, RAG and RLM
`feature`, `size:M`, depends on FE-3
FE-5 was split in two (see the comment on #6): FE-5a is the base that the login and chat tickets need, and FE-5b adds the edge-case scenarios.
- **Scope:**
  - `mock_client.py` with `MockClient`, implementing the `Client` protocol from `api_client.py`; FE-7's `make_client` picks it when `USE_MOCK_API=true`
  - the demo users (`viewer`, `analyst`, `admin`) and role tokens; the role is kept so FE-5b can refuse actions
  - streaming with `MOCK_STREAM_DELAY` between tokens
  - scenario selection by keyword (spec §8), checked in table order with the default last, built so FE-5b only adds scenarios
  - the **default** scenario: a cited policy answer (simple RAG)
  - the **"summarize" / "root cause" / "outage"** scenario: RLM research with plan, batches and aggregation
  - per-thread memory: a follow-up on the same thread emits a memory `activity` naming the earlier topic (used by FE-9)
  - `send_feedback` records the call; `resume` returns a single `error` event until FE-5b
- **Acceptance:** both scenarios produce a valid event sequence; every emitted event parses with `parse_event`.
- **Unit tests** (`tests/test_mock_client.py`, with `MOCK_STREAM_DELAY=0`):
  - `MockClient` satisfies the `Client` protocol
  - login with each demo user → the right role; a wrong password → `unauthorized`
  - **default:** activity includes `input_guard`, `supervisor`, `retrieval_agent`, `validator` and `response_agent`; final has citations
  - **"summarize":** `research_agent` steps include plan, batch-1..n and aggregate
  - tokens joined together equal `final.answer`
  - a second question on the same thread emits a memory activity; a new thread doesn't
  - a question matching two keyword rows picks the earlier row
  - every emitted event round-trips through `parse_event` (proves contract conformance), with a helper FE-5b reuses
  - `send_feedback` is recorded

### FE-5b: Mock backend client: tools, HITL and errors
`feature`, `size:M`, depends on FE-5a
- **Scope:** add the remaining spec §8 scenarios to `MockClient`:
  - **"employee" / "who owns" / "service catalog":** an MCP tool call for analyst and admin; `error(forbidden)` for viewer
  - **"reindex" / "audit log":** an `interrupt` for admin; `error(forbidden)` for other roles
  - `resume(thread_id, approved)` continues the interrupted thread after approve or reject
  - **"ignore previous" / "system prompt":** blocked by the input guard
  - **"fallback" / "degraded":** an answer with `degraded: true`
  - **"rate limit":** raises `ApiError(rate_limited)` with `retry_after`
  - **"disconnect":** a few tokens, then `ApiError(unreachable)`
- **Acceptance:** every scenario in spec §8 produces a valid event sequence; `resume` continues after approve or reject.
- **Unit tests** (extend `tests/test_mock_client.py`, with `MOCK_STREAM_DELAY=0`):
  - **"who owns" as analyst:** `tool_agent` activity; **as viewer:** `error(forbidden)`
  - **"reindex" as admin:** an `interrupt` event; **as analyst:** `error(forbidden)`
  - **"ignore previous":** guard block, no `retrieval_agent`
  - **"fallback":** `final.degraded == True`
  - **"rate limit":** raises `ApiError(429, retry_after>0)`
  - **"disconnect":** at least one token, then `ApiError(unreachable)`
  - `resume(approved=True)` and `resume(approved=False)` each end with `final`, with different text; `resume` on a thread with no pending interrupt → `error`
  - every new scenario's events round-trip through `parse_event`

### FE-6: Session state helpers
`feature`, `size:S`, depends on FE-1
- **Scope:** `state.py` with `init_state`, `reset_conversation`, `logout(reason)`.
- **Unit tests** (`tests/test_state.py`, using a plain dict):
  - `init_state` sets every key, and leaves existing values alone when called twice
  - `reset_conversation` creates a new `thread_id`, clears messages, activity and pending interrupt, and keeps the token
  - `logout` clears the token and role and sets a flash message

### FE-7: Login screen and auth gate
`feature`, `size:M`, depends on FE-4 or FE-5a, and FE-6
- **Scope:** a form posting to `/auth/login`; stores the JWT and role; the app body stays hidden until login; any 401 returns to login.
- **Unit tests** (`tests/test_auth.py`):
  - `make_client(settings, token)` returns the mock client when `USE_MOCK_API=true`, otherwise the API client, with the token passed through
  - `handle_login(state, client, user, pw)`: on success it stores the token, username and role; on `ApiError` it returns an error message and leaves state unchanged
  - `handle_api_error(state, ApiError("unauthorized"))` logs out and sets the flash; other codes don't log out
- **Test steps:**
  - **UI tests** (AppTest):
    - wrong password → an error appears and the chat input is absent
    - valid login → the chat input is present
  - **Manual:**
    1. Open the app; only the login form shows.
    2. Sign in as `viewer`/`wrong`; an error shows.
    3. Sign in as `analyst`/`analyst123`; the chat and activity columns appear.
    4. Force a 401 (mock: corrupt the token in state, or a stopped backend with an expired JWT); the app returns to login with a notice.

### FE-8: Sidebar
`feature`, `size:S`, depends on FE-7
- **Scope:** user and role, New conversation, Log out, trace link (falls back to the project link), thread id, mock-mode badge.
- **Unit tests** (`tests/test_sidebar.py`):
  - `trace_link(state, settings)` returns the last run's `trace_url`; falls back to `LANGSMITH_PROJECT_URL`; returns `None` when neither is set
  - `role_label(role)` maps viewer, analyst and admin to display names; an unknown role is shown unchanged
- **Test steps:**
  - **UI tests** (AppTest): after one answer, click New conversation → the thread id changes and the history is empty.
  - **Manual:**
    1. The sidebar shows the username, role and mock badge.
    2. Ask a question; the trace link now points to that run's `trace_url`.
    3. Ask again; the link changes.
    4. Log out; back on the login screen, with state cleared.

### FE-9: Chat window with streaming and multi-turn
`feature`, `size:L`, depends on FE-7
- **Scope:**
  - two-column layout (spec §3.2), history render, `st.chat_input`
  - a stream loop that dispatches every event type
  - the same `thread_id` on every request
- **Unit tests** (`tests/test_stream.py`), on a pure `apply_event(turn, state, event)` reducer plus a fake client:
  - tokens accumulate into the turn's answer in order
  - `final` appends an assistant message with the answer, citations, `run_id` and `degraded`, and sets `last_trace_url`
  - `interrupt` sets `pending_interrupt`; `activity` is passed to `merge_activity`
  - `send_prompt` appends the user message and calls the client with the current `thread_id`; two prompts → the same `thread_id`
- **Test steps:**
  - **UI tests** (AppTest):
    - ask → the assistant message holds the final answer
    - ask twice → 4 messages
  - **Manual:**
    1. With `MOCK_STREAM_DELAY=0.1`, ask a question; the text appears word by word.
    2. Ask a follow-up; the mock memory activity references the earlier topic.
    3. Interact with the feedback widget (forces a rerun); the history stays intact.

### FE-10: Citations and feedback
`feature`, `size:M`, depends on FE-9
- **Scope:**
  - one citation expander each, showing title, type, date, access level and excerpt
  - `st.feedback("thumbs")` plus an optional comment, sent to `/feedback` with the `run_id`
- **Unit tests** (`tests/test_chat.py`):
  - `citation_title(c)` formats `doc_id#chunk · title`; `citation_meta(c)` includes type, date and access level
  - `build_feedback(run_id, thumbs_index, comment)` maps 1 → score 1 and 0 → score 0, and an empty comment → `None`
  - `submit_feedback` with a fake client calls `send_feedback` once and marks the message as rated; a second call is a no-op
  - when the fake client raises `ApiError`, `submit_feedback` returns a warning string and doesn't raise
- **Test steps:**
  - **UI tests** (AppTest): after the default question, the expander count equals the number of citations.
  - **Manual:**
    1. Expand a citation; all 5 fields show.
    2. Click thumbs-down, add a comment and send; a confirmation toast shows.
    3. With a real or respx backend, check that `/feedback` received the `run_id`.

### FE-11: Agent activity panel
`feature`, `size:L`, depends on FE-3 and FE-9
- **Scope:**
  - pure functions `format_activity`, `merge_activity` (keyed by node and step) and `current_state`
  - a timeline with status icons and raw-JSON expanders, updated live
- **Unit tests** (`tests/test_activity.py`):
  - `format_activity` for each node and status → the right icon and label; tool and retrieval details summarised
  - `merge_activity`: running then done for the same node and step → 1 row; different steps → 2 rows; done followed by a new running row → appended
  - `current_state` reads intent and retries from the supervisor event; an empty list → the idle state
- **Test steps:**
  - **UI tests** (AppTest): a default question → the panel lists `input_guard`, `supervisor`, `retrieval_agent`, `validator` and `response_agent`.
  - **Manual:**
    1. Ask "summarize the outages"; rows appear while the answer streams, with each batch as its own row.
    2. Expand a row; it shows the raw JSON.
    3. The "fallback" question shows a degraded icon.

### FE-12: Human-in-the-loop approval card
`feature`, `size:M`, depends on FE-5b, FE-9 and FE-11
- **Scope:** an `interrupt` event shows a card with the action, its arguments, and Approve and Reject buttons; the decision goes to `/chat/resume`, which streams the continuation.
- **Unit tests** (`tests/test_approval.py`):
  - `decide(state, approved)` sets `resume_decision` and clears `pending_interrupt`
  - `run_resume(state, client)` calls `client.resume(thread_id, approved)` with the current thread, then clears `resume_decision`
  - `decide` with no pending interrupt is a no-op
- **Test steps:**
  - **UI tests** (AppTest as admin):
    - "reindex documents" → the card is shown
    - click Approve → the card is gone, a new assistant message arrives, and the activity shows `hitl` done
    - repeat with Reject → a rejection message
  - **Manual:**
    1. As admin, ask "reindex documents"; the card shows `reindex_documents` and its arguments.
    2. Approve; the answer streams on the same thread id.
    3. As analyst, the same question is refused and no card appears.

### FE-13: Error states
`feature`, `size:M`, depends on FE-5b and FE-9
- **Scope:** everything in spec §6:
  - 403 shows inline "no access"
  - 429 shows "wait N seconds"
  - `degraded` shows a banner
  - an unreachable backend or broken stream keeps the partial answer and adds Retry
- **Unit tests** (`tests/test_errors.py`):
  - `error_text(code, message, retry_after)` for `forbidden`, `rate_limited` (contains "12 seconds"), `unreachable`, `timeout`, `blocked`, and an unknown code (falls back to the message)
  - `is_retryable(code)` is true for unreachable, timeout and bad_response, and false for forbidden and rate_limited
  - `apply_event` with an error after 3 tokens → the message keeps the partial answer, the error and the original prompt
  - `degraded_banner(message)` returns the text only when `degraded` is true
- **Test steps:**
  - **UI tests** (AppTest, one case per row of spec §6):
    - viewer asks "who owns" → "You don't have access"
    - "rate limit" → "12 seconds"
    - "fallback" → a degraded warning
    - "disconnect" → the partial text is kept and a Retry button appears; clicking it re-sends the prompt
  - **Manual:**
    1. Trigger each mock keyword and compare against spec §6.
    2. With `USE_MOCK_API=false` and no backend running, ask; you get an "unreachable" message and Retry, not a traceback.

### FE-14: End-to-end UI tests with AppTest
`test`, `size:M`, depends on FE-5b, FE-12 and FE-13
- **Scope:** consolidate `tests/test_app.py` into one suite covering the demo path:
  - login failure
  - RAG
  - RLM
  - viewer refusal
  - admin approve and resume
  - rate limit
  - new conversation
- **Unit tests:** none of its own; this is the integration suite that sits on top of the unit tests from FE-3 to FE-13.
- **Test steps:**
  1. `uv run pytest tests/test_app.py -v` passes in under 60s with `MOCK_STREAM_DELAY=0`.
  2. Green in CI (FE-2).
  3. Mutation check: break one handler on purpose (e.g. ignore `interrupt`); at least one test fails. Then revert.

### FE-15: Dockerfile for the UI
`chore`, `size:S`, depends on FE-1
- **Scope:** `python:3.12-slim` with uv and `uv sync --frozen --no-dev`, serving on 8501; `.dockerignore`.
- **Unit tests:** none (container config); verified by build and run.
- **Test steps:**
  1. `docker build -t assistant-ui frontend` succeeds, and the image has no dev dependencies (`pip list` shows no pytest).
  2. `docker run -p 8501:8501 -e USE_MOCK_API=true assistant-ui`; the app loads at localhost:8501, and login works.
  3. `-e API_BASE_URL=http://api:8000` is reflected in the settings.
  4. CI can optionally build the image.

### FE-16: Frontend docs and demo script
`docs`, `size:S`, depends on FE-14
- **Scope:**
  - README Getting started (run steps, the demo users, a link to the mock scenario table) and the status line
  - sync implementation changes back into `frontend.md`
  - a demo walkthrough for the 45-minute presentation
- **Unit tests** (`tests/test_docs.py`):
  - every relative link in `README.md`, `project-scope.md`, `frontend/frontend.md` and `backend/backend.md` points to an existing file
  - every keyword in the spec §8 table triggers its scenario in the mock client, so the docs and the mock can't drift
- **Test steps:**
  1. A fresh clone follows the README alone up to a running app.
  2. Every markdown link resolves (check with `lychee` or by hand).
  3. Run the demo script start to finish against the mock; each step behaves as written.

### Blocked on the backend (record only, not in M1–M4)
*Switch the UI to the live API.* This is now planned as backend milestone BE5 Integration in [backend/tasks.md](../backend/tasks.md):
- **BE-27:** the shared SSE contract, which checks event payloads against spec §5 without running services.
- **BE-28 to BE-33:** real HTTP journeys that use this frontend's `ApiClient` against the running backend.
- **BE-34:** the FE-14 demo path in AppTest with `USE_MOCK_API=false`.

A frontend change that touches `events.py` or `api_client.py` should keep BE-27's schema test green.

## Suggested order
FE-1 → (FE-2, FE-3, FE-6, FE-15 in parallel) → (FE-4, FE-5a) → FE-7 → FE-8, FE-9 (FE-5b alongside) → FE-10, FE-11, FE-13 → FE-12 → FE-14 → FE-16.

