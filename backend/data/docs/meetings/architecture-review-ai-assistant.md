---
doc_id: MTG-410
title: Architecture Review Board, AI Assistant
department: Engineering
document_type: meeting_notes
access_level: internal
created_date: 2025-07-28
---

# Architecture Review Board, AI Assistant

## Proposal

AI Engineering presented the enterprise AI assistant architecture (ARC-104).

## Questions raised

- How does the assistant stop a viewer seeing confidential documents? Each access level is a separate namespace, and retrieval only searches the namespaces the user's role allows.
- What happens if the vector database is down? A local BM25 fallback answers in degraded mode, and the UI says so.
- How are administrative actions controlled? Reindexing and viewing the audit log need human approval and are written to the audit log.

## Decision

Approved for an internal pilot, with a review after three months.
