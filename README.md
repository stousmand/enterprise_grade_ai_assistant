# enterprise_grade_ai_assistant

[![frontend](https://github.com/stousmand/enterprise_grade_ai_assistant/actions/workflows/frontend.yml/badge.svg?branch=main)](https://github.com/stousmand/enterprise_grade_ai_assistant/actions/workflows/frontend.yml)
[![backend](https://github.com/stousmand/enterprise_grade_ai_assistant/actions/workflows/backend.yml/badge.svg?branch=main)](https://github.com/stousmand/enterprise_grade_ai_assistant/actions/workflows/backend.yml)

An enterprise-grade AI Assistant that answers questions from organizational knowledge sources, while demonstrating modern agentic AI patterns, observability, security controls and production-ready engineering practices.

> **Status:** v0.2. The Streamlit frontend is complete and runs against a scripted mock backend. The backend has login, health checks and the retrieval pipeline; the agent graph and chat endpoints are next.

## Overview

Employees ask questions in a chat interface. The assistant searches internal documents (policies, architecture documents, runbooks, incident reports, product specifications and meeting notes), answers with cited evidence, and explains how it reached the answer. It keeps conversation context, calls external tools when needed, and limits information and tools to what each user's role allows.

The demo company is a fictional commercial bank, and all documents and enterprise data are mock data.

## Key capabilities

- **Multi-agent orchestration:** LangGraph supervisor, retrieval, research, tool and response agents.
- **Recursive Language Model (RLM) research:**
  - explores the document collection
  - writes Python search plans
  - analyzes batches with recursive sub-agents
  - aggregates the findings
- **Hybrid retrieval:** dense and BM25 search in Pinecone, with reranking, metadata filters and source attribution.
- **Transparent UI:** streaming chat, plus a live activity panel showing the active node, tool calls, retrieval status, memory updates and validation results.
- **Security:** JWT login, role-based access to documents and tools, prompt-injection defences, input and output guardrails, citation validation and PII redaction.
- **Observability:** LangSmith traces for every conversation, agent transition, tool call and retrieval step, plus structured JSON logs.
- **Resilience:**
  - per-user token-bucket rate limiting, retries and timeouts
  - graceful degradation when the LLM, vector database or MCP server fails

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI]
    UI -- SSE --> API[FastAPI: auth, RBAC, rate limit]
    API --> G[LangGraph orchestrator]
    G --> SUP[Supervisor]
    SUP --> RET[Retrieval agent]
    SUP --> RES[Research agent - RLM]
    SUP --> TOOL[Tool agent]
    RET & RES & TOOL --> VAL[Validator]
    VAL --> RESP[Response agent]
    RET --> PC[(Pinecone hybrid index)]
    TOOL --> MCP[MCP server]
    G --> LLM[Anthropic Claude]
    G -.-> LS[LangSmith]
```

## Technology stack

| Layer | Choice |
|-------|--------|
| Frontend | Streamlit |
| Backend | Python 3.12, FastAPI (async) |
| Orchestration | LangGraph |
| LLM | Anthropic Claude (Sonnet 5.5 and Haiku 5.5) |
| Retrieval | Pinecone (dense + BM25 hybrid, reranking) |
| Tools | FastMCP server, pandas analysis tool |
| Observability | LangSmith, structlog |
| Deployment | Docker Compose |

The full stack is in [project-scope.md](project-scope.md#2-technology-stack).

## Roles

| Role | Chat and search | Analytics and MCP tools | Administrative tools |
|------|:-:|:-:|:-:|
| Viewer | ✓ | | |
| Analyst | ✓ | ✓ | |
| Administrator | ✓ | ✓ | ✓ (with human approval) |

## Getting started

You need `git` and [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 for you. On Windows, set up WSL first: see [Developing on Windows](#developing-on-windows).

### Run the app

```bash
git clone https://github.com/stousmand/enterprise_grade_ai_assistant.git
cd enterprise_grade_ai_assistant/frontend
uv sync
cp .env.example .env            # USE_MOCK_API=true: no backend or API keys needed
uv run streamlit run app.py
```

Open `http://localhost:8501` and sign in as one of the demo users:

| Username | Password | Role | Can |
|----------|----------|------|-----|
| `viewer` | `viewer123` | Viewer | Search public and internal documents |
| `analyst` | `analyst123` | Analyst | Also confidential documents and the MCP tools |
| `admin` | `admin123` | Administrator | Also restricted documents, and admin actions after approval |

The mock backend picks a scripted scenario from keywords in your question, such as "summarize" for multi-document research or "reindex" for an action that needs approval. The full list is the [mock scenario table](frontend/frontend.md#8-running). For a guided tour, follow the [demo script](demo-script.md).

### Run the tests

```bash
cd frontend && uv run pytest     # unit tests and end-to-end UI tests
cd ../backend && uv sync && uv run pytest
```

### Run the backend

The backend doesn't serve chat yet, so the UI keeps using the mock. To start the API on its own:

```bash
cd backend
JWT_SECRET="$(openssl rand -hex 32)" uv run python -m assistant   # http://localhost:8000/health
```

For a lasting setup, copy `backend/.env.example` to `backend/.env` and set `JWT_SECRET` there. `.env` is git-ignored.

## Documentation

| Document | Contents |
|----------|----------|
| [demo-script.md](demo-script.md) | Step-by-step walkthrough for a 45-minute presentation, with the prompts to ask and what to expect |
| [project-scope.md](project-scope.md) | Objective, technology stack, frontend and backend summaries |
| [frontend/frontend.md](frontend/frontend.md) | Streamlit chat, agent activity panel, SSE event contract, error states, mock scenarios |
| [backend/backend.md](backend/backend.md) | API, RBAC, agent graph, RLM, retrieval, tools, memory, security, observability |
| [frontend/tasks.md](frontend/tasks.md), [backend/tasks.md](backend/tasks.md) | The build broken into GitHub issues (FE-<n>, BE-<n>), including the integration tests |

## Developing on Windows

On Windows, develop inside **WSL 2 (Ubuntu)**, not directly on Windows.

**Why:** Windows Smart App Control blocks executables and compiled Python modules that Microsoft doesn't recognise. That covers most files in a freshly built `.venv`: the venv's `python.exe`, `pytest.exe`, and `.pyd` modules such as `_ssl`, `_bcrypt` and `_uuid_utils`. Every block shows the same message, *"An Application Control policy has blocked this file (os error 4551)"*. Which files get blocked also changes from day to day. Smart App Control doesn't apply inside WSL, so the tests and servers run normally there. Turning Smart App Control off isn't a good alternative, because it can't be turned back on without reinstalling Windows.

### 1. Install WSL and Ubuntu

In PowerShell, run the following command, then restart Windows:

```powershell
wsl --install -d Ubuntu
```

Open **Ubuntu** from the Start menu and create your Linux user. Run all the remaining steps in the **Ubuntu terminal**, not PowerShell.

### 2. Install the basics

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y git curl
```

### 3. Install uv

uv also downloads Python 3.12, which the `.python-version` files in `frontend/` and `backend/` ask for.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
uv --version
```

### 4. Set your git identity

Use the same name and email as on Windows. To see them, run `git config --global user.name` and `git config --global user.email` in PowerShell.

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
git config --global core.autocrlf input
```

### 5. Sign in to GitHub

```bash
sudo apt install -y gh
gh auth login        # GitHub.com → HTTPS → "Login with a web browser"
gh auth setup-git
```

If `apt` can't find `gh`, install it with the official steps at [cli.github.com](https://cli.github.com/).

### 6. Clone the repository inside Linux

Clone into your Linux home folder, **not** under `/mnt/c/...`. Files under `/mnt/c` are slow to access from WSL, and Windows security tools still scan them.

```bash
mkdir -p ~/src && cd ~/src
git clone https://github.com/stousmand/enterprise_grade_ai_assistant.git
cd enterprise_grade_ai_assistant
```

Once WSL works, do all your work in this copy. Working in both this copy and an old Windows copy lets them drift apart.

### 7. Run the tests

```bash
cd ~/src/enterprise_grade_ai_assistant/backend && uv sync && uv run pytest
cd ../frontend && uv sync && uv run pytest
```

All tests should pass with plain `uv run pytest`.

### 8. Run the apps and open them from Windows

Start the backend. Use `--host 0.0.0.0` so the Windows side can reach it.

```bash
cd ~/src/enterprise_grade_ai_assistant/backend
JWT_SECRET="$(openssl rand -hex 32)" uv run python -m assistant --host 0.0.0.0
```

Check it from PowerShell. The response should be `200` with an `X-Request-ID` header:

```powershell
curl.exe -i http://localhost:8000/health
```

The Streamlit frontend runs with `uv run streamlit run app.py` from `frontend/`. Open it at `http://localhost:8501` in your Windows browser.

### 9. Open the project in VS Code

Install the **WSL** extension in VS Code. Then run this in Ubuntu:

```bash
cd ~/src/enterprise_grade_ai_assistant && code .
```

VS Code reopens connected to WSL. Its terminal, Python and Claude Code all run inside Linux.

### Workarounds you no longer need

Inside WSL, drop the workarounds that were used on Windows:
- `uv run python -m pytest` instead of `uv run pytest`
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`
- `--basetemp=<folder>` for the `pytest-of-<user>` cleanup error
- temporary CI steps for manual checks (curl, starting the server, generating bcrypt hashes)

## Repository layout

| Path | Contents |
|------|----------|
| `frontend/` | Streamlit client: specification (`frontend.md`), task list (`tasks.md`) and code |
| `backend/` | FastAPI backend: specification (`backend.md`), task list (`tasks.md`), code in `src/assistant/`, mock corpus in `data/docs/` |
| `.github/workflows/` | CI: `frontend.yml` and `backend.yml` run each side's tests on PRs and on pushes to `main` |
| `project-scope.md` | Project-level design document |
| `demo-script.md` | Presentation walkthrough against the mock backend |