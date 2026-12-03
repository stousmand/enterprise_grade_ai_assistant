---
doc_id: ARC-115
title: Network and VPN Design
department: IT Operations
document_type: architecture
access_level: restricted
created_date: 2023-12-04
---

# Network and VPN Design

## Segmentation

The network is divided into zones: internet edge, DMZ, application, data and management. Traffic between zones passes through firewalls with default-deny rules. The management zone is reachable only from privileged access workstations.

## Remote access VPN

Employees connect through an always-on VPN client that authenticates with a device certificate and the user's single sign-on. Sessions idle for 30 minutes disconnect automatically. The VPN concentrators run as an active-passive pair in each data centre.

## Firewall changes

All firewall rule changes go through change management with a peer review. Emergency changes must be reviewed within one working day.

## Monitoring

Concentrator health, session counts and unusual disconnect rates are monitored, and alerts go to the network on-call engineer.
