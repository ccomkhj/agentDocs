# Payments service

Owner: team-billing. Runbook for the `payments-api` service.

## Declined and failed charges

When a card charge fails, the service does not give up immediately:

- Soft declines (insufficient funds, issuer unavailable) are retried with
  exponential backoff: after 1 hour, 6 hours, 24 hours and 72 hours.
- Hard declines (stolen card, closed account) are never retried.
- After the fourth failed attempt the subscription moves to `past_due` and the
  customer receives the dunning email sequence.

Configuration lives in `config/retry.yaml`:

    max_attempts: 4
    backoff_hours: [1, 6, 24, 72]

## Idempotency

Every write request must carry an `Idempotency-Key` header. Keys are stored for
24 hours. Replaying a request with the same key returns the original response.

## Known issues

TODO(maria): the webhook consumer drops events when Redis fails over (BILL-482).
TODO(jun): migrate the ledger export from cron to the job queue.
