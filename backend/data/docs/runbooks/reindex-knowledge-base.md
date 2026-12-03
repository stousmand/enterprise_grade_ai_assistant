---
doc_id: RUN-201
title: Reindex the Knowledge Base
department: AI Engineering
document_type: runbook
access_level: confidential
created_date: 2025-08-18
---

# Reindex the Knowledge Base

## When to use

Reindex the AI assistant's knowledge base when documents have been added, changed or reclassified, or when search results look stale.

## Approval

Reindexing is an administrative action. When an administrator asks the assistant to reindex documents, the assistant pauses and shows an approval card; the reindex runs only after the administrator approves it. Every reindex is recorded in the audit log.

## Steps

1. Check that no other reindex is running.
2. Run the ingestion script with upload enabled. It parses every document, chunks it, embeds it and upserts it to the namespace that matches its access level.
3. Confirm the chunk counts per namespace match the ingestion report.
4. Run the evaluation script and check that retrieval quality has not dropped.

## Rollback

If the new index performs worse, restore the previous index snapshot and raise an incident with the AI Engineering team.

## Expected duration

About 10 minutes for the full corpus.
