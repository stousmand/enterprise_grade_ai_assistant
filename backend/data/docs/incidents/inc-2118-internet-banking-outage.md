---
doc_id: INC-2118
title: Internet Banking Outage, October
department: Digital Channels
document_type: incident_report
access_level: confidential
created_date: 2025-10-14
---

# Internet Banking Outage, October

## Summary

On 13 October, internet banking was unavailable for 3 hours. A firewall change applied without peer review blocked traffic from the web tier to the session database, and the failover that followed did not work as expected.

## Root cause

An emergency firewall change was made at 09:05 without the required peer review. It removed a rule the web tier needed. The team assumed the session database had failed and started a failover, which had not been rehearsed and stalled when the standby could not reach the same blocked network.

## Contributing factors

- emergency changes were not reviewed within one working day, as the network design requires
- the failover was attempted before the cause was understood

## Actions

1. Enforce peer review of emergency firewall changes within one working day (done).
2. Include network dependencies in failover rehearsals (in progress).
