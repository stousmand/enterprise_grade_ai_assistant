---
doc_id: ARC-104
title: Enterprise AI Assistant Architecture
department: Engineering
document_type: architecture
access_level: internal
created_date: 2025-07-21
---

# Enterprise AI Assistant Architecture

## Purpose

The enterprise AI assistant answers employee questions from approved internal documents, with citations, and runs a small set of tools on the user's behalf. This document describes its main components and how it behaves when a dependency fails.

## Components

- **Streamlit UI**: chat window plus an agent activity panel that shows each step the agent takes.
- **FastAPI backend**: authentication with JWTs, role-based access control and a per-user rate limit.
- **LangGraph orchestrator**: an input guard, a supervisor that routes each question, retrieval, research and tool agents, a validator and a response agent.
- **Pinecone hybrid index**: dense and BM25 sparse vectors, with one namespace per access level.
- **MCP server**: employee directory, service catalog and incident records.

## Access control

Each role maps to the namespaces it may search. Viewers search public and internal documents; analysts add confidential; administrators add restricted. Administrative tools, such as reindexing documents or viewing the audit log, need human approval before they run.

## Rate limits

Each user has a token bucket sized by role. When the bucket is empty, the API returns HTTP 429 with a Retry-After header, and the UI tells the user how many seconds to wait. See RUN-220 for handling rate limit alerts.

## Degraded mode and fallback

If Pinecone is unavailable or times out, retrieval falls back to a local BM25 index over the same chunks, with the same namespace filtering. Answers produced this way are marked degraded, and the UI shows a banner saying search is running in fallback mode. If the language model fails, the assistant retries, then falls back to a smaller model, then returns a short degraded reply.

## Security controls

The input guard blocks prompt-injection attempts, such as requests to ignore previous instructions or reveal the system prompt. Retrieved text is treated as data, never as instructions. The validator checks every citation before the answer is shown.

## Observability

Every conversation is traced in LangSmith, and the backend writes structured JSON logs with a request ID.
