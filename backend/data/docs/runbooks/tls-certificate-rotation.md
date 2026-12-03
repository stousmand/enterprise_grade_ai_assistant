---
doc_id: RUN-205
title: TLS Certificate Rotation
department: IT Operations
document_type: runbook
access_level: confidential
created_date: 2024-03-11
---

# TLS Certificate Rotation

## Purpose

Most of the Bank's services rotate their TLS certificates automatically through the certificate rotation job. This runbook covers checking the job and rotating a certificate by hand when it fails.

## Daily checks

1. Open the certificate dashboard and look for any certificate expiring within 30 days.
2. Check the rotation job's last run. A run that ends with warnings may not have renewed every certificate.

## Manual rotation

1. Request a new certificate from the internal certificate authority.
2. Deploy it to the service's secret store.
3. Restart or reload the service so it picks up the new certificate.
4. Confirm the new expiry date from outside the network.

## Lessons from incidents

INC-2041 and INC-2077 were both caused by certificates that expired after the rotation job failed silently. Since then, a rotation failure pages the on-call engineer, and expiry alerts go to the owning team as well as IT Operations.
