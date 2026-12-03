---
doc_id: RUN-220
title: Responding to API Rate Limit Alerts
department: AI Engineering
document_type: runbook
access_level: internal
created_date: 2025-09-05
---

# Responding to API Rate Limit Alerts

## Background

The AI assistant's API gives each user a rate limit based on their role. When a user exceeds it, they get HTTP 429 with a Retry-After header. An alert fires when more than 5% of requests in 10 minutes are rate limited.

## Steps

1. Check whether one user or many are being limited. One user sending many requests may be a script or a stuck client.
2. If many users are affected, check for a recent change to the rate limit settings.
3. Raise the limits temporarily only with the AI Engineering lead's approval, and record the change.

## Related

See the Enterprise AI Assistant Architecture (ARC-104).
