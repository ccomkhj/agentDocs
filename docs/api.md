# REST API

Base URL: `http://<host>:8321`. JSON in, JSON out. Authenticate with
`Authorization: Bearer <key>` when the server has keys configured; the root key
may add `X-AgentDocs-Workspace: <name>`.

Errors have one shape:

```json
{"error": {"type": "NotFound", "message": "no such file: /missing.md"}}
```

| Status | Meaning |
|---|---|
| 400 | Invalid path, parameter, regex or request body |
| 401 | Missing or invalid API key |
| 403 | Read-only key or drive, wrong workspace, or open mode from a non-local host |
| 404 | No such file or directory |
| 409 | Destination exists, or file still being indexed |
| 413 | File larger than `AGENTDOCS_MAX_FILE_MB` |

## Files

| Method | Path | Description |
|---|---|---|
| `PUT` | `/v1/files/{path}` | Upload. The request body is the file. `?wait=false` returns before indexing finishes. `201` for a new file, `200` for an overwrite. |
| `GET` | `/v1/files/{path}` | Download the original bytes. `?inline=1` for `Content-Disposition: inline`. |
| `DELETE` | `/v1/files/{path}` | Delete a file; `?recursive=true` for a directory. |
| `GET` | `/v1/stat?path=` | Metadata of one file. |
| `GET` | `/v1/ls?path=/dir` | Immediate children of a directory. |
| `GET` | `/v1/glob?pattern=**/*.pdf&path=/&limit=1000` | Files matching a glob. |
| `GET` | `/v1/read?path=&offset=1&limit=2000` | Extracted text as a list of lines. |
| `POST` | `/v1/move` | `{"source": "/a", "destination": "/b"}` |
| `POST` | `/v1/edit` | `{"path", "old_string", "new_string", "replace_all": false}` |

A file object:

```json
{
  "path": "/reports/q3.pdf", "size": 48213, "sha256": "…",
  "content_type": "application/pdf", "kind": "pdf", "status": "ready",
  "lines": 412, "chunks": 31, "version": 2,
  "created_at": 1765432100.1, "updated_at": 1765439000.5
}
```

`kind` is `text`, `pdf`, `docx`, `pptx`, `xlsx`, `html` or `binary`. `status`
is `ready`, `pending` (indexing) or `failed` (stored, but text extraction
failed; see `error`). `lines` is `null` for files without text.

## Search

`POST /v1/search` (or `GET` with query parameters; `q` is an alias of `query`)

```json
{"query": "termination notice period", "path": "/contracts", "glob": "*.pdf",
 "mode": "hybrid", "limit": 10}
```

```json
{
  "mode": "hybrid",
  "results": [
    {"path": "/contracts/acme.pdf", "lines": [118, 131], "score": 0.98361,
     "heading": "8. Term and termination", "matched": ["keyword", "semantic"],
     "text": "Either party may terminate …"}
  ]
}
```

A `note` field appears when the server had to deviate, for example when it fell
back to keyword search because the embedding model was unavailable.

## Grep

`POST /v1/grep`

```json
{"pattern": "INV-\\d{6}", "path": "/", "glob": "*.md", "ignore_case": false,
 "context": 1, "limit": 100, "files_only": false}
```

```json
{
  "matches": [{"path": "/billing/log.md", "line": 14, "text": "Paid INV-004211",
               "before": ["## March"], "after": [""]}],
  "counts": {"/billing/log.md": 1},
  "truncated": false, "files_scanned": 1, "used_index": true
}
```

`used_index` tells you whether the trigram index narrowed the scan;
`truncated` is true when `limit` or the time budget cut the search short.

## Server

| Method | Path | Description |
|---|---|---|
| `GET` | `/healthz` | Liveness; no auth. |
| `GET` | `/v1/info` | Version, workspace, counts, backends, whether auth is on. |
| `GET` | `/v1/keys` | List API keys (root key only). |
| `POST` | `/v1/keys` | `{"name", "workspace": "default", "read_only": false}` → includes the `token`, shown once. |
| `DELETE` | `/v1/keys/{id}` | Revoke a key. |
| `POST` | `/mcp` | The MCP endpoint, see [mcp.md](mcp.md). |
