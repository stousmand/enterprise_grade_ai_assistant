---
doc_id: ARC-120
title: Service Catalog and Ownership Model
department: IT Operations
document_type: architecture
access_level: internal
created_date: 2024-04-17
---

# Service Catalog and Ownership Model

## Purpose

The service catalog is the single list of the Bank's technology services. It answers "who owns this service?" and tells responders who to call during an incident.

## What the catalog records

For each service: its name, owning team, service tier, on-call contact, dependencies and runbooks. Tier 1 services are critical to customers or payments and have 24/7 on-call cover.

## Ownership rules

Every service has exactly one owning team. The team lead is accountable for the service, and the on-call engineer is the first contact out of hours. Ownership changes are recorded in the catalog before they take effect.

## Employee directory

The catalog links each team to the employee directory, so responders can find team members, their roles and their managers. Both are available to analysts through the AI assistant's tools.

## Example

| Service | Owning team | Tier | On-call |
|---|---|---|---|
| card-authorisation-gateway | Payments Platform | 1 | Sam Okafor |
| mobile-banking-api | Digital Channels | 1 | Digital Channels rota |
| batch-settlement | Core Banking Operations | 1 | Core Banking rota |
| knowledge-assistant | AI Engineering | 2 | AI Engineering rota |
