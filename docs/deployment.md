# Deployment

## Single node

One process, one directory. This comfortably serves a team: SQLite in WAL mode
handles many concurrent readers, and the index and blobs are plain files you
can back up with any tool.

```bash
export AGENTDOCS_API_KEY=$(openssl rand -hex 24)
export AGENTDOCS_DATA_DIR=/var/lib/agentdocs
agentdocs serve --host 0.0.0.0 --port 8321
```

or `docker compose up -d` with the bundled `docker-compose.yml` (data in the
`agentdocs-data` volume, model cache included).

Put TLS in front. With Caddy that is two lines:

```
docs.example.com {
    reverse_proxy localhost:8321
}
```

Then connect agents to `https://docs.example.com/mcp` with the key.

The web UI's writes are checked against the request's origin, so the proxy
must pass the public host name on. Caddy does; with nginx add
`proxy_set_header Host $host;` (or `X-Forwarded-Host`).

In a container every client looks remote, so a keyless server refuses all
requests unless `AGENTDOCS_ALLOWED_HOSTS` names the `Host` values to trust. The
bundled compose file sets `localhost,127.0.0.1` and publishes the port on
`127.0.0.1` only; set `AGENTDOCS_API_KEY` and `AGENTDOCS_BIND=0.0.0.0` to serve
other machines.

**Backups:** stop writes or use `sqlite3 index.db ".backup backup.db"` for the
index, and copy the `blobs/` directory. The blobs are the source of truth: with
them and the index's file table you can always rebuild search structures with
`agentdocs reindex`.

## Scale-out

When one machine is not enough, or you want replicas for availability, move
the two stateful parts out of the process:

```bash
export AGENTDOCS_DATABASE_URL=postgresql://agentdocs:...@db.internal/agentdocs
export AGENTDOCS_STORAGE_URL=s3://my-bucket/agentdocs
pip install "agentdocs-server[postgres,s3] @ git+https://github.com/ccomkhj/agentDocs"
agentdocs serve --host 0.0.0.0
```

- **PostgreSQL** needs the `vector` (pgvector) and `pg_trgm` extensions; the
  schema is created on first start. Details in [postgres.md](postgres.md).
- **Object storage** can be S3 or anything S3-compatible. Set
  `AGENTDOCS_S3_ENDPOINT` for R2, MinIO or GCS interoperability mode.
- **Replicas** are identical and stateless. The MCP endpoint runs in stateless
  mode, so no sticky sessions are needed.
- **Embeddings:** the default local model runs inside each replica. For heavy
  ingest, point `AGENTDOCS_EMBEDDINGS=openai:<model>` at a hosted or
  self-hosted embedding service instead.

`deploy/docker-compose.scale.yml` wires this up locally with Postgres and
MinIO so you can try it:

```bash
export AGENTDOCS_API_KEY=$(openssl rand -hex 24)
docker compose -f deploy/docker-compose.scale.yml up -d --scale agentdocs=3
```

Moving from SQLite to PostgreSQL: start the new stack empty and re-upload with
`agentdocs add <dir> --url <new server>` (or script `GET /v1/files/...` from
the old server into `PUT /v1/files/...` on the new one).

## Security checklist

- [ ] `AGENTDOCS_API_KEY` is set. Open mode only serves the local machine, and
      `AGENTDOCS_ALLOWED_HOSTS` must never be set on a port others can reach.
- [ ] TLS terminates in front of agentDocs.
- [ ] Each agent or team has its own workspace key; agents that only need to
      look things up get `--read-only` keys.
- [ ] `AGENTDOCS_MAX_FILE_MB` matches what you expect people to upload.
- [ ] The data directory, database and bucket are not world-readable.

What agentDocs does on its own: API keys are stored as SHA-256 hashes;
workspaces are isolated at the storage layer; downloads are served with a
sandboxing CSP and `nosniff`; path traversal (`..`) is rejected; regex searches
run under a time budget; zip-bomb-style Office files are refused by the
parsers.

What it does not do (yet): OAuth, per-folder permissions, audit logs,
encryption at rest (use your disk's or bucket's), rate limiting (use your
proxy's).
