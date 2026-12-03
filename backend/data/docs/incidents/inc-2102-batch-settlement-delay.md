---
doc_id: INC-2102
title: Batch Settlement Delay
department: Core Banking Operations
document_type: incident_report
access_level: internal
created_date: 2025-09-27
---

# Batch Settlement Delay

## Summary

On 26 September, the nightly batch settlement finished four hours late. Settlement ran four hours late after a database failover that had not been rehearsed.

## Impact

Merchant settlements were credited late, and 60 business customers complained. No funds were lost.

## Root cause

The settlement database primary failed at 23:40. The on-call engineer followed the failover runbook, but the steps had not been rehearsed for 14 months and the runbook referred to a connection alias that no longer existed. Finding the right alias took three hours.

## Contributing factors

- the quarterly failover rehearsal had been skipped twice
- a configuration change to the connection aliases in June did not update the runbook

## Actions

1. Rehearse failover on every tier 1 database each quarter (in progress).
2. Update the failover runbook as part of any alias change (done).
