# Changelog

## 0.1.0

First release.

- File drive with workspaces: `ls`, `glob`, `stat`, `read`, `write`, `edit`, `move`, `delete`
- Text extraction for PDF, DOCX, PPTX, XLSX, HTML, Markdown, CSV, JSON and source code
- Hybrid search: BM25 + embeddings fused with reciprocal rank fusion
- `grep`: regex over extracted text, accelerated by a trigram index
- MCP server over Streamable HTTP and stdio; REST API; CLI; Python library and client; web UI
- Backends: SQLite or PostgreSQL (pgvector, pg_trgm); local disk or S3-compatible storage;
  model2vec, fastembed or any OpenAI-compatible embedding endpoint
- API keys bound to workspaces, optional read-only
- `agentdocs sync`: mirror an S3 prefix or a Google Drive folder into a workspace,
  incrementally, with optional deletion of files removed at the source
