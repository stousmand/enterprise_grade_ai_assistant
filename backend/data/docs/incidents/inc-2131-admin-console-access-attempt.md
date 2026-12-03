---
doc_id: INC-2131
title: Unauthorised Access Attempt on the Admin Console
department: Information Security
document_type: incident_report
access_level: restricted
created_date: 2025-11-19
---

# Unauthorised Access Attempt on the Admin Console

## Summary

On 18 November, Information Security detected 230 failed sign-ins to the administration console from one internal workstation over 20 minutes.

## Detection

The audit log review flagged the burst of failed sign-ins. The workstation belonged to a contractor whose access had ended the previous week but whose device had not been collected.

## Response

The workstation was isolated, the contractor's remaining accounts were disabled, and the audit log was checked for successful access. None was found.

## Root cause

The leaver process disabled the contractor's user account but did not revoke the device certificate, so the device could still reach the internal network.

## Actions

1. Revoke device certificates as part of the leaver process (done).
2. Alert on more than 20 failed admin sign-ins in 10 minutes (done).
