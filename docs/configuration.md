# Configuration

agentDocs needs no configuration to run locally. Everything below is optional
and set through environment variables (most also exist as CLI flags; run
`agentdocs --help`).

| Variable | Default | Meaning |
|---|---|---|
| `AGENTDOCS_DATA_DIR` | `~/.agentdocs` | Where the SQLite index and local blobs live. |
| `AGENTDOCS_DATABASE_URL` | `sqlite:///<data_dir>/index.db` | `sqlite:///path` or `postgresql://user:pass@host/db`. |
| `AGENTDOCS_STORAGE_URL` | `<data_dir>/blobs` | A directory, `file:///path`, or `s3://bucket/prefix`. |
| `AGENTDOCS_S3_ENDPOINT` | (AWS) | Endpoint for S3-compatible stores (R2, MinIO, GCS). `AWS_ENDPOINT_URL` also works. Credentials come from the usual AWS variables or instance role. |
| `AGENTDOCS_EMBEDDINGS` | `model2vec:minishlab/potion-retrieval-32M` | `provider[:model]`, see below. |
| `AGENTDOCS_API_KEY` | (unset) | Root API key. Unset means open mode, localhost only. |
| `AGENTDOCS_ALLOWED_HOSTS` | (unset) | Open mode normally serves only requests from this machine addressed to `localhost`. This comma-separated list (or `*`) names further `Host` values to accept from **any** client. A `Host` header is easy to forge, so use it only on ports that are not reachable by others (e.g. a container port published on `127.0.0.1`). |
| `AGENTDOCS_READ_ONLY` | `false` | Reject every write and hide the write tools from agents. |
| `AGENTDOCS_HOST` / `AGENTDOCS_PORT` | `127.0.0.1` / `8321` | Bind address of `agentdocs serve`. |
| `AGENTDOCS_MAX_FILE_MB` | `100` | Upload size limit. |
| `AGENTDOCS_CHUNK_SIZE` | `1200` | Target chunk size in characters. Run `agentdocs reindex` after changing it. |
| `AGENTDOCS_WORKERS` | `2` | Background indexing threads. |
| `AGENTDOCS_MIN_SIMILARITY` | `0.15` | Semantic matches below this cosine similarity are never returned. `0` disables the cut-off. |
| `AGENTDOCS_CORS_ORIGINS` | (unset) | Comma-separated origins allowed to call the API from a browser. The bundled UI needs none. |

Variables read by [`agentdocs sync`](sync.md): `AGENTDOCS_S3_ENDPOINT` and the
usual AWS credentials for S3 sources; `GOOGLE_APPLICATION_CREDENTIALS` (a
service-account key file, needs the `gdrive` extra) or `AGENTDOCS_GDRIVE_TOKEN`
(an OAuth access token) for Google Drive sources.

Client-side variables for the CLI: `AGENTDOCS_URL` (talk to a remote server),
`AGENTDOCS_API_KEY`, `AGENTDOCS_WORKSPACE`.

## Embeddings

| Value | What it is | Needs |
|---|---|---|
| `model2vec[:model]` | Static embeddings: a lookup table, no neural network at query time. Fast on CPU. Default model `minishlab/potion-retrieval-32M` (English). For other languages try `model2vec:minishlab/potion-multilingual-128M`. | One-time download from Hugging Face. |
| `fastembed[:model]` | ONNX transformer models such as `BAAI/bge-small-en-v1.5`. Better quality, slower ingest. | `pip install "agentdocs-server[fastembed]"` |
| `openai[:model]` | Any server implementing OpenAI's `POST /embeddings`. Default model `text-embedding-3-small`. | `OPENAI_API_KEY`; set `AGENTDOCS_OPENAI_BASE_URL` for Ollama (`http://localhost:11434/v1`), vLLM, LM Studio, etc. |
| `hash[:dim]` | Dependency-free lexical hashing. Not semantic; meant for tests and air-gapped machines. | Nothing. |
| `none` | Keyword search and grep only. | Nothing. |

Switching models is safe: each file remembers which model embedded it, vectors
from different models are never compared, and the server re-embeds stale files
in the background at startup (or run `agentdocs reindex`).

If the model cannot be loaded (no network on first start, wrong key), agentDocs
keeps working in keyword mode and says so in search results and logs.

## Workspaces and keys

```bash
agentdocs keys create "research-agent" --workspace research
agentdocs keys create "support-bot"    --workspace support --read-only
agentdocs keys list
agentdocs keys revoke <id>
```

- A workspace is an isolated file tree. It is created on first write.
- A workspace key can only ever touch its workspace.
- The root key (`AGENTDOCS_API_KEY`) can address any workspace with the
  `X-AgentDocs-Workspace` header (or `?workspace=`), and manage keys over REST
  (`/v1/keys`).
- Creating the first key ends open mode: from then on every request needs a key.
