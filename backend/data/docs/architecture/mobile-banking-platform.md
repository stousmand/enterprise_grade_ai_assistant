---
doc_id: ARC-110
title: Mobile Banking Platform Architecture
department: Digital Channels
document_type: architecture
access_level: confidential
created_date: 2024-09-12
---

# Mobile Banking Platform Architecture

## Overview

The mobile banking platform serves the iOS and Android apps. Requests go through the API gateway to the mobile backend services, which call core banking, payments and the identity service.

## Login flow

Customers sign in with a passcode or biometrics. The identity service issues short-lived tokens signed with a key held in the hardware security module. The API gateway presents a public TLS certificate that is renewed every 90 days by the certificate rotation job.

## Dependencies

- identity service (tier 1)
- API gateway (tier 1)
- core banking read replicas
- push notification provider

## Ownership

The platform is owned by the Digital Channels team. The service catalog lists the team's on-call rota for out-of-hours contact.

## Known risks

Certificate renewal depends on the rotation job completing successfully. A failed renewal is not visible to the app teams unless expiry monitoring raises an alert.
