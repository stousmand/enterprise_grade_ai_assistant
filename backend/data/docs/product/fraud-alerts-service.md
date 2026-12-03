---
doc_id: PRD-318
title: Fraud Alerts Service
department: Payments
document_type: product_spec
access_level: confidential
created_date: 2024-11-25
---

# Fraud Alerts Service

## Purpose

Scores each card authorisation for fraud risk and sends customers a real-time alert when a transaction looks suspicious.

## Scoring

The service combines a machine-learning model with rules. The card-authorisation gateway calls it with a 50 millisecond budget; if the call times out, the gateway uses rules-only scoring.

## Alerts

Suspicious transactions trigger a push notification asking the customer to confirm or decline. Declined confirmations freeze the card.

## Data

Model features include merchant category, amount, location and device. Card numbers are tokenised before scoring.
