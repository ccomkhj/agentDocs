# PostgreSQL backend

SQLite is the default and is fine for one node. Use PostgreSQL when several
stateless agentDocs replicas must share one index. Blobs must then be shared
too (`AGENTDOCS_STORAGE_URL=s3://...`), see [deployment.md](deployment.md).

## Requirements

- PostgreSQL 16 or 17 (developed against 16; CI runs `pgvector/pgvector:pg17`). Older
  versions down to 13 should work but are not tested.
- Extensions [`vector`](https://github.com/pgvector/pgvector) (pgvector 0.5+)
  and `pg_trgm` (a standard contrib module).
- A UTF-8 database. Any non-Turkic locale works (`en_US.UTF-8`, `C.UTF-8`, ICU).
- Python extra: `pip install 'agentdocs-server[postgres]'` (psycopg 3 + pool, pgvector).

## Quick start

```bash
docker run -d --name agentdocs-pg -p 5432:5432 \
  -e POSTGRES_USER=agentdocs -e POSTGRES_PASSWORD=secret -e POSTGRES_DB=agentdocs \
  pgvector/pgvector:pg17

export AGENTDOCS_DATABASE_URL=postgresql://agentdocs:secret@localhost:5432/agentdocs
agentdocs serve          # or any other command: add, search, grep, ...
```

The schema is created on first connect, in the first schema of the role's
`search_path` (normally `public`), inside one transaction guarded by an advisory
lock, so replicas may start at the same time. Later starts run no DDL.

`CREATE EXTENSION vector` needs a superuser (pgvector is not a "trusted"
extension). If the application role is not one, run once per database:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
```

The role then only needs `CREATE` on its schema.

## What is created, and why

| Object | Purpose |
|---|---|
| `files`, unique `(workspace, path)` | One row per file. `path` is `COLLATE "C"`, so a directory is the b-tree range `path >= '/dir/' AND path < '/dir/\U0010FFFF'` whatever the database locale; globs are `path ~ regex` on top. |
| `files_status` (partial b-tree) | Finds `pending`/`failed` files without scanning. |
| `chunks` + `chunks_file (file_id, ord)` | Chunk text, heading, line range and its `tsvector`. |
| `chunks_tsv` (GIN on `tsv`) | Keyword search. |
| `chunk_vectors (file_id, ord, vector)` | One pgvector `vector` per chunk, in a narrow table of its own. |
| `file_text` + `file_text_trgm` (GIN, `gin_trgm_ops`) | Whole-file text and the trigram index that lets `grep` skip files. |
| `api_keys` | API keys (hashed). |
| text search configuration `agentdocs`, dictionary `agentdocs_stem` | English stemming *without* a stop word list. |

Child rows reference `files` with `ON DELETE CASCADE`. `chunks.tsv` and
`chunk_vectors.vector` use `STORAGE MAIN` (kept in the heap row rather than
TOAST): ranking and vector search read them for many rows per query.

## How queries run

**Keyword search.** ASCII punctuation is turned into spaces before
`to_tsvector`, so `retry_client.py` or `v1.2.3` are found by their parts. Each
chunk's vector also holds its file's path (weight A; text is B, headings C).
The query's words are OR-ed. They are stemmed with `english`, which drops stop
words; if nothing else is left the stop words are used. Quoted phrases must
match word for word, and non-ASCII words are prefix-matched. The score is
`sum(ts_rank(term) * idf(term))`, where a term's rarity is measured among the
matching chunks. PostgreSQL reads the `tsvector` of every matching chunk to rank
it, so the cost grows with the number of matches, not with the corpus.

**Vector search** is exact: a scan over the vectors in scope (workspace, path
filter, embedder id), ordered by cosine distance. There is no ANN index yet:

- the dimension is only known at run time (and two embedders coexist during a
  re-embed), which rules out a plain HNSW index on the column;
- a partial expression index (`USING hnsw ((vector::vector(256)) vector_cosine_ops)`)
  is picked up by the planner, but filters are applied *after* the index has
  returned its `hnsw.ef_search` (40) nearest rows. Measured on pgvector 0.6 with
  20,000 chunks: a directory filter matching 400 chunks returned 1 row for
  `LIMIT 20`. pgvector 0.8 has iterative index scans that address this; using
  them is future work.

**Grep.** `iter_text` asks the trigram index for the files containing the
regex's literals (`text ILIKE '%literal%'`, ASCII case-insensitive). If at most
5,000 files in the database match, only those are read. Otherwise, or when the
regex has no usable literal, files are streamed in path order with keyset
pagination. No transaction or connection stays open between batches. The
trigram index is not partitioned by workspace: a literal that is common across
all workspaces falls back to streaming even if it is rare in one of them.

## Rough numbers

One PostgreSQL 16 process on a laptop-class VM, synthetic English-like corpus
with 256-dimensional vectors, medians, client round trip included:

| | 2,000 files / 20,000 chunks | 10,000 files / 100,000 chunks |
|---|---|---|
| keyword, rare term | 1.5 ms | 2.3 ms |
| keyword, two terms matching half of all chunks | 30 ms | 125 ms |
| vector, whole workspace | 15 ms | 55 ms |
| vector, one directory (2% of the chunks) | 1.3 ms | 2.2 ms |
| grep feed, selective literal | 1.5 ms | 3 ms |
| grep feed, no literal (every text is sent) | 90 ms | 515 ms |
| indexing (10 chunks per file, no embedding) | 7 ms per file | |

Exact vector search is linear in the chunks in scope: expect about 0.5 s per
million 256-dimensional vectors, more for larger models.

## Tuning

- `AGENTDOCS_PG_POOL_SIZE` (default 10): connections per agentDocs process.
  Keep `replicas x pool size` under `max_connections`.
- Server-side prepared statements are not used, so PgBouncer in transaction
  mode works.
- Give PostgreSQL enough `shared_buffers` to hold `chunks` and `chunk_vectors`;
  both searches are in-memory scans when it does.
- Bulk loads go faster with a larger `maintenance_work_mem` and
  `gin_pending_list_limit`; leave autovacuum on (it also flushes the GIN
  pending lists and keeps planner statistics fresh).
- Stemming is English. Other languages are still indexed and matched word by
  word (the stemmer mostly leaves them alone).
- With a Turkic database locale (`tr_TR`, `az_AZ`) the grep prefilter turns
  itself off and words with a capital `I` may be missed by keyword search.

## Moving from SQLite

There is no cross-backend migration, and `agentdocs reindex` rebuilds an index
from the blobs of the *same* deployment only. Start the PostgreSQL deployment
empty and upload again:

```bash
AGENTDOCS_DATABASE_URL=postgresql://... agentdocs add ./my-files --to /
```

## Running the tests against PostgreSQL

```bash
AGENTDOCS_TEST_POSTGRES_URL=postgresql://agentdocs:secret@localhost:5432/agentdocs \
  python -m pytest tests/test_index_contract.py tests/test_postgres.py
```
