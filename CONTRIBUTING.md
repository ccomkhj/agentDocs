# Contributing

Thanks for helping. agentDocs aims to stay small and readable, so the bar for
new code is "does the simplest thing that works, with a test".

## Setup

```bash
git clone https://github.com/ccomkhj/agentDocs && cd agentDocs
uv sync                             # creates .venv with the dev tools
uv run pytest                       # ~10 seconds, no network, no model download
uv run ruff check . && uv run ruff format .
```

To run the index contract suite against PostgreSQL as well:

```bash
docker run -d --name agentdocs-pg -p 5432:5432 -e POSTGRES_PASSWORD=postgres pgvector/pgvector:pg17
uv sync --extra postgres
AGENTDOCS_TEST_POSTGRES_URL=postgresql://postgres:postgres@localhost:5432/postgres uv run pytest
```

Run the server against a scratch directory while developing:

```bash
AGENTDOCS_DATA_DIR=/tmp/agentdocs-dev AGENTDOCS_EMBEDDINGS=hash uv run agentdocs serve
```

The web UI is a single file, `src/agentdocs/web/index.html`, re-read on every
request: edit and reload.

## Where things live

See [docs/architecture.md](docs/architecture.md). In short: `service.py` is the
product, `index/`, `storage/` and `embeddings.py` are the pluggable backends,
`mcp_server.py`, `api.py` and `cli.py` are thin surfaces over `Drive`.

## Good first contributions

- A parser for another format (`parsers.register_parser`): EPUB, EML/MSG, RTF, ODT.
- A sync connector (Google Drive, OneDrive, Notion, S3): list the source, call
  `Drive.put` for what changed.
- Search quality: an evaluation set and script, a reranker stage, CJK tokenisation.
- An `Index` backend: implement the ABC and pass `tests/test_index_contract.py`.

## Pull requests

- Add or update tests; `tests/test_index_contract.py` is the specification for
  index backends and must pass for all of them.
- Keep tool descriptions in `mcp_server.py` precise: they are prompts, and
  agents read them literally.
- No new required dependencies without a good reason. Optional extras are fine.

By contributing you agree that your contributions are licensed under the
Apache License 2.0.
