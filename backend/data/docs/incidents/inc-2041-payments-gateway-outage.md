---
doc_id: INC-2041
title: Payments Gateway Outage, March
department: Payments
document_type: incident_report
access_level: internal
created_date: 2025-03-18
---

# Payments Gateway Outage, March

## Summary

On 17 March, card payments failed for 2 hours and 10 minutes. The card schemes could not connect to the card-authorisation gateway, so about 310,000 card transactions were declined.

## Impact

- customers could not pay by card in shops or online
- 1,900 complaints were received; fees caused by the outage were refunded

## Timeline

- 06:02: the edge proxies' TLS certificate expired; scheme connections started failing
- 06:15: monitoring alerted on the decline rate
- 07:40: the expired certificate was identified
- 08:12: a new certificate was deployed and traffic recovered

## Root cause

Root cause: an expired TLS certificate on the card-authorisation gateway. The certificate rotation job had failed three weeks earlier, and its failure did not alert anyone. Expiry monitoring was configured, but its alerts went to a mailbox no one watched.

## Contributing factors

- the rotation job reported failure only in its own log
- expiry alerts were not routed to the owning team

## Actions

1. Page the on-call engineer when the rotation job fails (done).
2. Route expiry alerts to the owning team (done).
3. Add certificate expiry to the weekly operations review (done).
