<div align="center">

# agentDocs

**A cloud drive your AI agents can actually search.**

Self-hosted file storage with hybrid search (BM25 + embeddings + regex), served over MCP.<br>
One command to run. One URL to connect. No vector database to operate.

[![CI](https://github.com/ccomkhj/agentDocs/actions/workflows/ci.yml/badge.svg)](https://github.com/ccomkhj/agentDocs/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![MCP](https://img.shields.io/badge/MCP-streamable%20HTTP%20%2B%20stdio-8A2BE2.svg)](https://modelcontextprotocol.io)

<img src="docs/assets/ui-search.png" alt="agentDocs web UI showing hybrid search results" width="860">

</div>

## Why

Coding agents are remarkably good at finding things in a local checkout: `grep`
for the exact string, `glob` for the file, `read` the lines around the hit.
That loop falls apart the moment the documents live in the cloud. Drive-style
search is keyword-only and returns files, not passages. A vector database
returns passages but cannot answer `grep "INV-2024-\d+"`, needs a pipeline in
front of it, and loses the folder structure people rely on.

agentDocs is the missing piece: a file drive whose native interface is the one
agents already know.

| | Cloud drive search | Vector DB + RAG pipeline | **agentDocs** |
|---|:---:|:---:|:---:|
| Keyword search (BM25) | ✅ | ➖ | ✅ |
| Semantic search | ➖ | ✅ | ✅ |
| Hybrid ranking | ➖ | sometimes | ✅ |
| Regex `grep` across all files | ➖ | ➖ | ✅ (trigram-indexed) |
| Returns passages with line numbers | ➖ | chunks, no lines | ✅ |
| Folders, `ls`, `glob`, `read`, `edit` | ✅ | ➖ | ✅ |
| PDF / Word / PowerPoint / Excel as text | partly | you build it | ✅ |
| Speaks MCP out of the box | ➖ | ➖ | ✅ |
| Setup | account + OAuth app | several services | one command |

## Quickstart

```bash
# 1. Run it (needs Python 3.10+ and uv; or use Docker, below)
uvx --from git+https://github.com/ccomkhj/agentDocs agentdocs serve

# 2. Connect your agent, e.g. Claude Code
claude mcp add --transport http agentdocs http://localhost:8321/mcp
```

Open <http://localhost:8321>, drag in a folder, and ask your agent a question
about it. That is the whole setup: SQLite and local disk underneath, a small
CPU-only embedding model downloaded on first start (about 130 MB, no API key).

<details>
<summary><b>Docker</b></summary>

```bash
git clone https://github.com/ccomkhj/agentDocs && cd agentDocs
docker compose up -d        # http://localhost:8321, data in a named volume
```
</details>

<details>
<summary><b>pip</b></summary>

```bash
pip install "git+https://github.com/ccomkhj/agentDocs"
agentdocs serve
```
</details>

<details>
<summary><b>Load files from the command line</b></summary>

```bash
agentdocs add ./handbook ~/Documents/contracts     # recursive, skips unchanged files
agentdocs search "what happens when a card payment fails?"
agentdocs grep "SEV-\d" --glob "*.md"
```

Add `--url https://docs.example.com --api-key ...` to any command to run it
against a remote server instead of the local data directory.
</details>

## Connect an agent

agentDocs serves MCP over Streamable HTTP at `/mcp` and over stdio.

| Client | How |
|---|---|
| **Claude Code** | `claude mcp add --transport http agentdocs http://localhost:8321/mcp` |
| **Cursor** | `~/.cursor/mcp.json`: `{"mcpServers": {"agentdocs": {"url": "http://localhost:8321/mcp"}}}` |
| **VS Code** | `.vscode/mcp.json`: `{"servers": {"agentdocs": {"type": "http", "url": "http://localhost:8321/mcp"}}}` |
| **Claude Desktop** (stdio) | `{"mcpServers": {"agentdocs": {"command": "uvx", "args": ["--from", "git+https://github.com/ccomkhj/agentDocs", "agentdocs", "mcp"]}}}` |
| **Anything else** | Point it at `http://<host>:8321/mcp`. With auth on, send `Authorization: Bearer <key>` (or append `?api_key=<key>` if the client cannot set headers). |

The web UI has a "Connect an agent" button that generates these snippets for
your server's address. More detail in [docs/mcp.md](docs/mcp.md).

## What the agent gets

Nine tools, named and shaped like the ones agents use on a local filesystem:

| Tool | Use it when |
|---|---|
| `search` | You know *what* you are looking for, not the words or the file. Hybrid ranking. |
| `grep` | You know an exact string, identifier, number or regex. |
| `glob` | You know (part of) a file name: `**/*.pdf`, `contracts/2024-*`. |
| `ls` | You want to look around. |
| `read` | You want the text of a file, or lines 120-180 of it. Works on PDFs and Office files. |
| `write` `edit` `move` `delete` | The agent keeps notes, fixes a doc, reorganises. Hidden in read-only mode. |

Output is plain text built for a context window, not JSON dumps. These are
real responses from the sample drive in [`examples/handbook`](examples/handbook):

```text
> search(query="what happens when a card payment fails?", limit=1)

1 passage for 'what happens when a card payment fails?' (hybrid search)

[1] /handbook/engineering/payments-service.md:1-18  (score 1.00, keyword+semantic)  § Payments service
# Payments service
...
## Declined and failed charges

When a card charge fails, the service does not give up immediately:

- Soft declines (insufficient funds, issuer unavailable) are retried with
  exponential backoff: after 1 hour, 6 hours, 24 hours and 72 hours.
- Hard declines (stolen card, closed account) are never retried.
```

```text
> grep(pattern="TODO\(\w+\)")

/handbook/engineering/payments-service.md
27:TODO(maria): the webhook consumer drops events when Redis fails over (BILL-482).
28:TODO(jun): migrate the ledger export from cron to the job queue.
```

```text
> read(path="/handbook/engineering/payments-service.md", offset=9, limit=3)

/handbook/engineering/payments-service.md (text, lines 9-11 of 28)
 9	- Soft declines (insufficient funds, issuer unavailable) are retried with
10	  exponential backoff: after 1 hour, 6 hours, 24 hours and 72 hours.
11	- Hard declines (stolen card, closed account) are never retried.
```

Every search hit carries a path and a line range, so the agent can `read` more
context and cite `path:line` in its answer.

## How it works

```mermaid
flowchart LR
    subgraph Clients
        A[AI agents<br/>MCP]
        B[Web UI]
        C[CLI / REST / Python]
    end
    subgraph agentDocs["agentDocs (stateless)"]
        D[Drive API<br/>ls · glob · read · grep · search · write]
        E[Ingest pipeline<br/>parse → chunk → embed]
    end
    subgraph Pluggable["Pluggable backends"]
        F[(Index<br/>SQLite → PostgreSQL)]
        G[(Blob store<br/>local disk → S3)]
        H[Embedder<br/>local model → any API]
    end
    A --> D
    B --> D
    C --> D
    D --> E
    D --> F
    D --> G
    E --> F
    E --> H
```

1. **Store.** The original bytes go to the blob store untouched. You can always
   download exactly what you uploaded.
2. **Extract.** PDF, DOCX, PPTX, XLSX, HTML, Markdown, CSV, JSON and source
   code become plain text (Markdown-flavoured, with `<!-- page N -->` markers
   for PDFs). Anything else is still stored and findable by name.
3. **Chunk.** Text is split on headings and paragraphs into passages that never
   cut a line, so every passage maps to an exact line range. Each chunk
   remembers the heading trail above it.
4. **Index, three ways.** BM25 over chunks (lexical), unit vectors per chunk
   (semantic), and a trigram index over whole-file text (regex).
5. **Search.** `search` runs BM25 and vector retrieval and fuses the two
   rankings with reciprocal rank fusion. `grep` extracts the literals your
   regex requires (`TODO\(\w+\): fix` needs `TODO(` and `): fix`), asks the
   trigram index which files contain them, and only scans those.

Design notes and the extension points are in
[docs/architecture.md](docs/architecture.md).

## Bring in what is already in the cloud

Files that live in S3 or Google Drive can be mirrored into the drive and kept
fresh, so the agent searches them with the same tools:

```bash
agentdocs sync s3://acme-docs/handbook --to /handbook
agentdocs sync gdrive://<folder-id> --to /team-drive --delete --every 15
```

Only new and changed files are downloaded. Google Docs arrive as Markdown,
Sheets as `.xlsx`, Slides as `.pptx`. `--delete` removes what was deleted at
the source and never touches files that came from anywhere else. Setup and
credentials are in [docs/sync.md](docs/sync.md).

## Start simple, scale later

Everything that grows with your data sits behind three small interfaces, each
selected by one environment variable. The application process itself keeps no
state, so you scale out by running more replicas.

| | Laptop / single node (default) | Team / production |
|---|---|---|
| Index | SQLite file (FTS5 + trigram) | `AGENTDOCS_DATABASE_URL=postgresql://...` (pgvector + pg_trgm) |
| Blobs | local directory | `AGENTDOCS_STORAGE_URL=s3://bucket/prefix` (S3, R2, MinIO, GCS) |
| Embeddings | local static model, CPU | `AGENTDOCS_EMBEDDINGS=openai:text-embedding-3-small`, or any OpenAI-compatible endpoint (Ollama, vLLM, ...) |
| Tenancy | one open workspace on localhost | API keys bound to isolated workspaces, optional read-only |

```bash
# a workspace and key per team or per agent
agentdocs keys create "support-bot" --workspace support --read-only
```

A ready-made scale-out stack (replicas + Postgres + MinIO) is in
[`deploy/docker-compose.scale.yml`](deploy/docker-compose.scale.yml); see
[docs/deployment.md](docs/deployment.md) and [docs/postgres.md](docs/postgres.md).
All settings are listed in [docs/configuration.md](docs/configuration.md).

## Performance

Measured with [`benchmarks/bench.py`](benchmarks/bench.py) on the default
SQLite backend, 4 vCPUs: 10,000 Markdown files, 91 MB of text, 75,589 chunks
with 256-dimensional vectors.

| Operation | p50 |
|---|---:|
| `search`, hybrid | 10 ms |
| `search`, keyword only | 5 ms |
| `search`, semantic only | 4 ms |
| `grep` for a literal (trigram index) | 0.2 ms |
| `grep` for a regex with literals (trigram index) | 3 ms |
| `grep` for a regex with no usable literal (full scan) | 159 ms |
| `read` 200 lines | < 0.1 ms |
| Ingest, single thread, excluding model inference | 138 files/s |

The corpus is synthetic (Zipf-distributed vocabulary) and vectors come from the
built-in hashing embedder, so these numbers measure the storage and retrieval
engine, not an embedding model. Run the script on your own hardware.

## Use it without an agent

**REST.** Everything the UI and the agents do is plain HTTP
([docs/api.md](docs/api.md)):

```bash
curl -T report.pdf localhost:8321/v1/files/reports/2024/report.pdf
curl "localhost:8321/v1/search?q=termination+notice+period&glob=*.pdf"
curl -X POST localhost:8321/v1/grep -d '{"pattern": "INV-\\d{6}", "context": 1}'
```

**Python, embedded.** No server at all, like SQLite:

```python
import agentdocs

drive = agentdocs.open("./my-drive")
drive.put("/contracts/acme.pdf", open("acme.pdf", "rb").read())
drive.write("/notes/call.md", "# Call with Acme\nThey want net-60 payment terms.")

for hit in drive.search("payment terms").hits:
    print(f"{hit.path}:{hit.start_line}-{hit.end_line}", hit.score)

drive.grep(r"net-\d+").matches  # regex, line by line
drive.read("/contracts/acme.pdf", offset=40, limit=20).lines
```

**Python, remote.** `agentdocs.Client("https://docs.example.com", api_key=...)`
has the same methods over REST.

## Security

- With no API key configured the server runs in **open mode** and only answers
  requests that come from the same machine and are addressed to `localhost`
  (which also blocks DNS-rebinding attacks from web pages). To serve anything
  else, set `AGENTDOCS_API_KEY`.
- Web pages on other origins cannot write to the drive through a visitor's
  browser: state-changing requests with a foreign `Origin` are refused.
- Workspace keys (`agentdocs keys create`) are stored hashed, bound to one
  workspace, and can be read-only. Workspaces never see each other's files.
- Uploaded files are served back with `Content-Security-Policy: sandbox` and
  `nosniff`, so an uploaded HTML or SVG file cannot script the UI's origin.
- `grep` runs with a time budget and refuses patterns that are expensive to
  compile, so a pathological regex cannot pin a worker.
- Put TLS in front (Caddy, nginx, a cloud load balancer); agentDocs speaks
  plain HTTP.

## Roadmap

- More sync sources: OneDrive / SharePoint, Notion, Confluence
- OAuth for MCP clients that require it
- OCR for scanned PDFs and images
- Optional reranker stage after fusion
- Per-folder permissions inside a workspace
- File version history

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[Apache-2.0](LICENSE). Copyright 2026 ccomkhj.
