# enterprise_grade_ai_assistant

[![frontend](https://github.com/stousmand/enterprise_grade_ai_assistant/actions/workflows/frontend.yml/badge.svg?branch=main)](https://github.com/stousmand/enterprise_grade_ai_assistant/actions/workflows/frontend.yml)
[![backend](https://github.com/stousmand/enterprise_grade_ai_assistant/actions/workflows/backend.yml/badge.svg?branch=main)](https://github.com/stousmand/enterprise_grade_ai_assistant/actions/workflows/backend.yml)

An enterprise-grade AI Assistant that answers questions from organizational knowledge sources, while demonstrating modern agentic AI patterns, observability, security controls and production-ready engineering practices.

> **Status:** Draft v0.1. The frontend and backend are both at the design stage. The frontend is planned to run against a mock backend first.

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

## Documentation

| Document | Contents |
|----------|----------|
| [project-scope.md](project-scope.md) | Objective, technology stack, frontend and backend summaries |
| [frontend/frontend.md](frontend/frontend.md) | Streamlit chat, agent activity panel, SSE event contract, error states, mock scenarios |
| [backend/backend.md](backend/backend.md) | API, RBAC, agent graph, RLM, retrieval, tools, memory, security, observability |
| [frontend/tasks.md](frontend/tasks.md), [backend/tasks.md](backend/tasks.md) | The build broken into GitHub issues (FE-<n>, BE-<n>), including the integration tests |

## Repository layout

| Path | Contents |
|------|----------|
| `frontend/` | Streamlit client: specification (`frontend.md`), task list (`tasks.md`) and code |
| `backend/` | FastAPI backend: specification (`backend.md`) and task list (`tasks.md`); the code will live here |
| `.github/workflows/` | CI: `frontend.yml` runs the frontend tests on PRs and on pushes to `main` |
| `project-scope.md` | Project-level design document |