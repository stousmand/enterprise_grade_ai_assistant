---
doc_id: RUN-214
title: VPN Disconnect Troubleshooting
department: IT Operations
document_type: runbook
access_level: internal
created_date: 2024-07-08
---

# VPN Disconnect Troubleshooting

## Symptoms

The VPN client shows "disconnected" repeatedly, or sessions drop every few minutes.

## Checks for the user

1. Make sure the laptop is on a stable network; switch from Wi-Fi to a cable if possible.
2. Restart the VPN client.
3. Check that the device certificate has not expired, in the client's status page.

## Checks for the Service Desk

1. Look up the user's session history on the concentrator.
2. If many users disconnect at the same time, check concentrator health and raise an incident.
3. Renew the device certificate if it has expired.

## Escalation

Escalate to the network on-call engineer if more than 50 users are affected.
