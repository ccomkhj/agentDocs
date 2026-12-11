# MCP reference

agentDocs exposes one MCP server with nine tools. Transports:

- **Streamable HTTP** at `http://<host>:8321/mcp` (stateless, JSON responses;
  works behind any load balancer).
- **stdio** via `agentdocs mcp`, serving the local data directory.

## Connecting

```bash
# Claude Code
claude mcp add --transport http agentdocs http://localhost:8321/mcp
# with a key
claude mcp add --transport http agentdocs https://docs.example.com/mcp \
  --header "Authorization: Bearer $AGENTDOCS_KEY"
```

```jsonc
// Cursor: ~/.cursor/mcp.json
{ "mcpServers": { "agentdocs": {
    "url": "https://docs.example.com/mcp",
    "headers": { "Authorization": "Bearer YOUR_API_KEY" } } } }

// VS Code: .vscode/mcp.json
{ "servers": { "agentdocs": {
    "type": "http",
    "url": "https://docs.example.com/mcp",
    "headers": { "Authorization": "Bearer YOUR_API_KEY" } } } }

// Claude Desktop (stdio): claude_desktop_config.json
{ "mcpServers": { "agentdocs": {
    "command": "uvx",
    "args": ["--from", "git+https://github.com/ccomkhj/agentDocs", "agentdocs", "mcp"],
    "env": { "AGENTDOCS_DATA_DIR": "/Users/me/agentdocs" } } } }
```

Clients that cannot send headers may put the key in the URL:
`https://docs.example.com/mcp?api_key=YOUR_API_KEY`. Prefer the header where
possible, since URLs end up in logs.

The key decides the workspace. The root key defaults to the `default` workspace
and may select another with the `X-AgentDocs-Workspace` header or
`?workspace=name`.

Run the stdio server read-only with `agentdocs mcp --read-only`; run the HTTP
server read-only with `AGENTDOCS_READ_ONLY=true`, or hand out read-only keys.

## Tools

All paths are absolute (`/reports/2024/q3.pdf`). All tools return plain text.

### `search(query, path="/", glob=None, mode="hybrid", limit=8)`

Ranked passages for a question, topic or keywords. `mode` is `hybrid` (BM25 +
embeddings fused), `keyword` or `semantic`. Put `"exact phrases"` in double
quotes. Each result has `path:start-end`, a score in (0, 1], which retrievers
matched, the heading trail and the passage text. Files without text (images,
archives) can match by file name.

### `grep(pattern, path="/", glob=None, ignore_case=False, context=0, output_mode="content", limit=50)`

Regex search, line by line, over the extracted text of every file in scope,
including PDFs and Office documents. Python/PCRE-style syntax. `output_mode`:
`content` (ripgrep-style `line:text`, context lines as `line-text`),
`files_with_matches`, or `count`.

### `glob(pattern, path="/", limit=200)`

Files by name. `*` and `?` stay inside one directory level, `**` crosses
levels, `{a,b}` and `[abc]` work. A relative pattern matches at any depth under
`path`. Most recently modified first.

### `ls(path="/")`

Immediate children of a directory: subdirectories with file counts, files with
kind, size and line count.

### `read(path, offset=1, limit=None)`

A file as text with line numbers, `cat -n` style. Up to 2,000 lines per call;
continue with `offset`. Non-text formats are shown as their extracted text.

### `write(path, content)`

Create or overwrite a UTF-8 text file. Searchable as soon as the call returns.

### `edit(path, old_string, new_string, replace_all=False)`

Exact string replacement in a plain-text file. `old_string` must be unique
unless `replace_all` is set. Not available for PDFs or Office files.

### `move(source, destination)`

Rename a file or a directory. The destination must not exist.

### `delete(path, recursive=False)`

Delete a file, or a directory with `recursive=true`.

## Tips for prompts

The server sends usage instructions to the client at initialisation, so most
agents need no extra prompting. If you write a system prompt anyway, the
pattern that works is: `search` or `grep` to locate, `read` around the returned
line numbers to verify, cite `path:line`.
