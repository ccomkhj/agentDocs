# Architecture

agentDocs is deliberately small: a few thousand lines of Python around three
interfaces. This page explains the moving parts and where to extend them.

## Layers

```
        MCP tools        REST API        CLI        Python (embedded)
            \               |             |              /
             +-------------- Drive ----------------------+      service.py
                               |
                            Engine          ingest pipeline, background work
               /               |               \
           Index           BlobStore          Embedder
   index/sqlite.py      storage/local.py    embeddings.py
   index/postgres.py    storage/s3.py
```

- **`Drive`** (`service.py`) is the whole product surface: `ls`, `glob`,
  `stat`, `read`, `search`, `grep`, `put`/`write`, `edit`, `move`, `delete`,
  scoped to one workspace. The MCP server, the REST API, the CLI and library
  users all call the same methods, so behaviour cannot drift between them.
- **`Engine`** owns the three backends and the ingest pipeline. It is the only
  object with a lifecycle (`resume()` at startup, `close()` at shutdown).
- **`Index`**, **`BlobStore`**, **`Embedder`** are abstract base classes. A
  backend is one module implementing one class.

The server process holds no state of its own. Two replicas pointed at the same
index and blob store behave like one.

## The ingest pipeline

`Drive.put(path, bytes)`:

1. Writes the bytes to the blob store under a fresh key.
2. Upserts the file row in the index with status `pending` (this bumps the
   file's `version` and drops the previous content). The old blob is deleted.
3. Runs `Engine._process`: `parsers.parse` → `chunking.chunk_text` →
   `Embedder.embed_documents` → `Index.set_content`, which flips the status to
   `ready`. With `wait=False` this step runs on a background thread instead and
   the call returns immediately.

`set_content` only applies if the file is still at the version that was
processed, so a slow indexing job can never overwrite a newer upload. Files
left `pending` by a crash are picked up again by `Engine.resume()`.

If the embedder is unavailable (offline, bad key), files are indexed without
vectors: keyword search and grep work, `search` reports that it fell back to
keyword mode, and `Engine.reembed()` fills the vectors in later. The same
mechanism re-embeds everything when you switch embedding models, because each
file records the id of the embedder that produced its vectors.

## Chunks keep their line numbers

`chunk_text` never cuts a line. It breaks at Markdown headings and blank lines,
targets about 1,200 characters per chunk with a small overlap, and records
`start_line`/`end_line` plus the trail of headings above the chunk. That is why
a search hit can be followed by `read(path, offset=start_line)` and cited as
`path:line`.

Before embedding, each chunk is prefixed with its file name and heading trail,
so "Refund policy" under `payments.md` embeds differently from the same words
elsewhere.

## Three indexes, one query path each

| Need | Structure | SQLite | PostgreSQL |
|---|---|---|---|
| Lexical ranking | inverted index over chunks | FTS5, `bm25()` | `tsvector` + GIN, `ts_rank` weighted by term rarity |
| Semantic ranking | one unit vector per chunk | BLOBs scanned with numpy | pgvector, exact cosine scan |
| Regex prefilter | trigram index over file text | FTS5 `trigram` tokenizer | `pg_trgm` GIN |

**Hybrid search** runs the lexical and the semantic retriever to depth
`max(4 × limit, 40)`, then fuses them with reciprocal rank fusion
(`score = Σ 1 / (60 + rank)`, scaled so rank 1 in every list is 1.0; a passage
only one of the two retrievers found tops out at 0.5). Semantic hits scoring
under half of the best semantic hit, or under `AGENTDOCS_MIN_SIMILARITY`, are
dropped as noise, at most three passages per file are returned by default, and
ties favour passages with a keyword match.

**grep** is line-oriented regex search over extracted text. Scanning every byte
of a drive does not scale, so `regex_literals.required_literals` parses the
pattern and collects substrings every match must contain. The index returns
only files containing all of them (case-insensitively; false positives are
fine, false negatives are not), and only those files are scanned with the real
regex. Patterns without a usable literal (`\d{4}-\d{2}`) fall back to a full
scan, bounded by a time budget. A property test
(`tests/test_grep.py::test_prefilter_agrees_with_brute_force`) checks the
prefilter against brute force.

Two details keep the shortcut exact. The index folds ASCII case only, while a
case-insensitive regex also equates `s`, `k` and `i` with a few non-ASCII
letters (`ſ`, the Kelvin sign, dotted and dotless `İ`/`ı`); files containing
those are flagged at ingest and always scanned for such patterns. And syntax
that only the matching engine understands (POSIX classes, fuzzy matching,
possessive quantifiers) switches the literal extraction or the whole-file
pre-check off rather than guessing.

## Paths and directories

Paths are absolute, POSIX style and case sensitive. Directories are implicit,
as in object stores: a directory exists while a file lives under it. Listing a
directory is a `GROUP BY` over a b-tree range scan on `(workspace, path)`, so
it stays fast with millions of files. Renaming a directory is one `UPDATE`
over the same range: it either moves every file or none. A name is never both
a file and a directory.

Scopes (`path` and `glob` arguments) compile to a `PathFilter`: a literal
prefix (range scan) plus an optional anchored regex derived from the glob,
evaluated inside the database.

## Workspaces and auth

Every row carries a workspace name, and every `Index` method takes one. A
`Drive` is bound to a single workspace, so isolation is structural rather than
a filter someone can forget. `auth.py` maps a bearer token to a `Principal`
(workspace, read-only flag, admin flag); see [deployment.md](deployment.md).

## Extending

- **A new file format:** `parsers.register_parser([".epub"], fn, kind="epub")`
  where `fn(bytes) -> str`.
- **A new embedding provider:** subclass `Embedder` (two methods), add it to
  `make_embedder`.
- **A new blob store:** subclass `BlobStore` (`put`, `get`, `delete`, optional
  `stream`), add a URL scheme in `storage/__init__.py`.
- **A new index backend:** subclass `Index` and make
  `tests/test_index_contract.py` pass. That suite is the specification; the
  SQLite and PostgreSQL backends both run against it.
- **A sync source** (OneDrive, Notion, ...): subclass `sync.Source` and yield
  one `RemoteFile` (path, fingerprint, `fetch`) per file; the engine in
  `sync/__init__.py` does the diffing, uploading and deleting. See
  [sync.md](sync.md).
