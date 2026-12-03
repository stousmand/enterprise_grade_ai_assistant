---
doc_id: RUN-210
title: Database Failover
department: Core Banking Operations
document_type: runbook
access_level: confidential
created_date: 2024-10-02
---

# Database Failover

## When to use

Fail over a core banking database when the primary is unavailable or badly degraded and cannot be recovered within 15 minutes.

## Steps

1. Declare an incident and page the database on-call engineer.
2. Stop batch jobs that write to the database, including batch settlement.
3. Promote the standby replica and repoint the connection alias.
4. Check replication lag was zero at promotion, then restart the batch jobs.
5. Rebuild a new standby from the promoted primary.

## Rehearsals

Failover must be rehearsed every quarter on each tier 1 database. INC-2102 and INC-2118 both showed that an unrehearsed failover takes far longer than planned.
