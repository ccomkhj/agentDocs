# Deploy checklist

Deploys go out Monday to Thursday, 10:00-16:00 local time. No Friday deploys.

1. CI is green on `main`.
2. Database migrations are backwards compatible (expand, then contract).
3. Feature flags default to off.
4. Canary at 5% of traffic for 15 minutes; watch error rate and p99 latency.
5. Roll out to 100%. Keep the previous release warm for one hour.

Rollback: `deployctl rollback payments-api --to previous`.
