---
doc_id: MTG-415
title: Post-Incident Review Panel, Q3 Outages
department: IT Operations
document_type: meeting_notes
access_level: confidential
created_date: 2025-10-09
---

# Post-Incident Review Panel, Q3 Outages

## Incidents reviewed

INC-2041, INC-2077, INC-2102 and INC-2118.

## Themes

1. **Certificate management.** Two outages came from certificates that expired after the rotation job failed without alerting anyone.
2. **Unrehearsed failover.** Two incidents ran long because failover steps had not been practised and the runbooks were out of date.
3. **Unreviewed changes.** Configuration and firewall changes made without peer review caused or worsened two incidents.

## Root cause pattern

In each case the technical fault was ordinary; the impact was large because monitoring, rehearsal or review had been skipped.

## Actions

1. Monthly certificate coverage report to the risk committee.
2. Quarterly failover rehearsal for every tier 1 service.
3. Peer review for all emergency changes within one working day.
