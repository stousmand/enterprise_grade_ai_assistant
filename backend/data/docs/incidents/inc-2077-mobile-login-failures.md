---
doc_id: INC-2077
title: Mobile Banking Login Failures
department: Digital Channels
document_type: incident_report
access_level: internal
created_date: 2025-07-02
---

# Mobile Banking Login Failures

## Summary

On 1 July, customers could not sign in to the mobile app for 95 minutes. The app rejected the API gateway's certificate.

## Impact

About 140,000 failed sign-in attempts. Internet banking was not affected.

## Root cause

A certificate rotation job failed silently, so the old certificate expired in production. The job's renewal step timed out, but it exited with a success code, so neither monitoring nor the team noticed.

## Contributing factors

- the expiry alert was raised for the wrong team after an ownership change that was not recorded in the service catalog
- this is the second certificate-related outage this year, after INC-2041

## Actions

1. Fix the rotation job's exit codes (done).
2. Record ownership changes in the service catalog before they take effect (done).
3. Review all certificates expiring in the next 90 days (done).
