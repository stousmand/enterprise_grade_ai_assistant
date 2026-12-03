---
doc_id: ARC-101
title: Card Authorisation Gateway Architecture
department: Payments
document_type: architecture
access_level: confidential
created_date: 2024-06-03
---

# Card Authorisation Gateway Architecture

## Overview

The card-authorisation gateway receives authorisation requests from the card schemes, checks them against fraud rules and account balances, and returns an approve or decline decision within 300 milliseconds. It handles about 400 requests per second at peak.

## Components

- **Edge proxies** terminate mutual TLS from the card schemes. Each proxy holds a server certificate and the scheme's client CA bundle.
- **Authorisation service** applies limits, balances and fraud scores.
- **Fraud scoring** calls the Fraud Alerts Service (PRD-318) with a 50 millisecond budget; if it times out, a rules-only score is used.
- **Ledger adapter** places holds on the core banking ledger.

## Ownership

The gateway is owned by the Payments Platform team, led by Dana Reyes. The service catalog lists Sam Okafor as the primary on-call contact. It is a tier 1 (critical) service.

## Certificates

The edge proxies' certificates are issued by the internal certificate authority with a one-year validity. Rotation is automated by the certificate rotation job (see RUN-205). Expiry monitoring alerts 30 days before a certificate expires.

## Resilience

The gateway runs active-active in two data centres. If one site fails, traffic shifts to the other through global load balancing. Failover is tested quarterly.
