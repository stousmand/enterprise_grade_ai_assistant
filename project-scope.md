# Project Scope: Enterprise Grade AI Assistant

**Status:** Draft v0.1
**Date:** 2 December 2026

## 1. Objective

Design and implement an enterprise-grade AI Assistant that answers questions from organizational knowledge sources, while demonstrating modern agentic AI patterns, observability, security controls and production-ready engineering practices.

## 2. Technology Stack

| Layer | Choice |
|-------|--------|
| Language | Python 3.12, managed with `uv` |
| Frontend | Streamlit (chat window + agent activity panel), `httpx` for SSE streaming |
| Backend | FastAPI, async throughout, Server-Sent Events for streaming |
| Orchestration | LangGraph (multi-agent `StateGraph`, `Send` fan-out, `interrupt()` for human approval) |
| LLM | Anthropic Claude: `claude-sonnet-5-5` (research and response agents), `claude-haiku-5-5` (routing, guard classifier, batch analysis); Sonnet → Haiku fallback |
| Vector database | Pinecone serverless, `dotproduct` index, one namespace per access level |
| Dense embeddings | Pinecone Inference `llama-text-embed-v2` |
| Sparse search | BM25 via `pinecone-text` BM25Encoder |
| Reranking | Pinecone Inference `bge-reranker-v2-m3` |
| Memory | LangGraph `AsyncSqliteSaver` checkpointer + rolling summarization |
| Tools / MCP | FastMCP server (stdio) + `langchain-mcp-adapters`; pandas for the analysis tool |
| Auth | Hardcoded users and roles, bcrypt password hashes, JWT |
| Validation | Pydantic, `pydantic-settings` for configuration |
| Resilience | `tenacity` retries, `asyncio.wait_for` timeouts, in-memory token-bucket rate limiter |
| Observability | LangSmith tracing and feedback, `structlog` JSON logs |
| Testing | pytest |
| Deployment | Docker, Docker Compose |

## 3. Frontend

A lightweight Streamlit client for chatting with the assistant and watching the agent work in real time. It covers login, multi-turn chat with streaming answers and citations, an agent activity panel (active node, tool calls, retrieval status, memory updates, validation results), human-in-the-loop approval and answer feedback. It holds no business logic.

Full specification: [frontend/frontend.md](frontend/frontend.md)

## 4. Backend

An async FastAPI service that owns authentication, RBAC, rate limiting, guardrails, the multi-agent LangGraph orchestration (including the Recursive Language Model research agent), Pinecone hybrid retrieval, tools and MCP, memory, error handling and LangSmith tracing.

Full specification: [backend/backend.md](backend/backend.md)

