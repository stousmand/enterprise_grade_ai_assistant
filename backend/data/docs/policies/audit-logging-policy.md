---
doc_id: POL-033
title: Audit Logging and Retention Policy
department: Risk and Compliance
document_type: policy
access_level: restricted
created_date: 2024-05-09
---

# Audit Logging and Retention Policy

## Scope

This policy applies to every system that processes customer data, payments, or administrative actions.

## What must be logged

Each audit log entry records who acted, what they did, when, from where, and the outcome. The following events are always logged:

- sign-ins, failed sign-ins and privilege changes
- changes to customer, account or payment data
- administrative actions, including reindexing search systems and viewing audit logs
- access to restricted documents

## Retention

Audit logs are retained for seven years in write-once storage. They cannot be edited or deleted by system administrators.

## Access to audit logs

Only Information Security, Internal Audit and named administrators may view the audit log. Every view of the audit log is itself logged. Administrators must have their access approved by a second person before each viewing session.

## Review

Information Security reviews privileged-access events weekly and reports anomalies to the Chief Information Security Officer.
