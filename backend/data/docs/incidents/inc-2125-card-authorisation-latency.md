---
doc_id: INC-2125
title: Card Authorisation Latency
department: Payments
document_type: incident_report
access_level: confidential
created_date: 2025-11-03
---

# Card Authorisation Latency

## Summary

On 2 November, card authorisations slowed from 120 milliseconds to over 2 seconds for 40 minutes, and about 4% of transactions timed out at the card schemes.

## Root cause

An intermediate certificate in the fraud service's trust chain expired. Calls from the gateway to the Fraud Alerts Service failed TLS validation and timed out, so the gateway fell back to rules-only fraud scoring after its 50 millisecond budget, but retries piled up and slowed every request.

## Contributing factors

- expiry monitoring covered leaf certificates but not intermediates
- a configuration change in October raised the retry count without review

## Actions

1. Monitor intermediate certificates as well as leaf certificates (done).
2. Review retry settings in change management (done).
