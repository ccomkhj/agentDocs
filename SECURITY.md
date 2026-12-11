# Security policy

## Reporting a vulnerability

Please do not open a public issue for security problems. Use GitHub's private
vulnerability reporting instead: **Security → Report a vulnerability** on this
repository. You will get an acknowledgement within a few days.

Helpful reports include the version or commit, the configuration (open mode or
API keys, SQLite or PostgreSQL), and a minimal reproduction.

## Scope

In scope: authentication or workspace-isolation bypasses, path traversal, code
execution through uploaded files or search queries, denial of service that a
single unauthenticated or low-privilege request can cause.

Out of scope: deployments that expose open mode by setting
`AGENTDOCS_ALLOWED_HOSTS=*` without an API key, and issues that require the
root API key.

The security model and a deployment checklist are described in
[docs/deployment.md](docs/deployment.md#security-checklist).
