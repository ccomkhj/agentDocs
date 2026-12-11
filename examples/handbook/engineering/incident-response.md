# Incident response

## Severity levels

| Level | Meaning | Response time |
|-------|---------|---------------|
| SEV-1 | Customer-facing outage or data loss | Page immediately, 5 minutes |
| SEV-2 | Degraded service, workaround exists | 30 minutes |
| SEV-3 | Minor bug, no customer impact | Next business day |

## On-call

The primary on-call engineer acknowledges pages within 5 minutes. If nobody
acknowledges, PagerDuty escalates to the secondary after 15 minutes and to the
engineering manager after 30 minutes.

## During an incident

1. Open a channel named `#inc-YYYYMMDD-short-name`.
2. Assign an incident commander. The commander does not debug; they coordinate.
3. Post an update every 20 minutes, even if nothing changed.
4. Prefer rolling back over fixing forward. A rollback takes about 4 minutes.

## Afterwards

Write a blameless postmortem within 3 business days. Template: `postmortem-template.md`.
