"""Scale-out index on PostgreSQL: many stateless app replicas, one database.

- lexical ranking: `tsvector` + GIN, scored with `ts_rank` weighted by term rarity
- semantic ranking: pgvector, exact cosine scan over the workspace's vectors
- grep prefilter: `pg_trgm` GIN index over whole-file text (`file_text`)

Needs the `vector` and `pg_trgm` extensions; see docs/postgres.md.
"""

from __future__ import annotations

import os
import re
import string
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np

from ..errors import Conflict, NotFound
from ..models import (
    READY,
    ApiKey,
    Chunk,
    ChunkHit,
    DirEntry,
    FileRecord,
    PathFilter,
    split_lines,
)
from ..paths import prefix_upper_bound
from .base import Index, query_terms

# `COLLATE "C"` makes paths compare bytewise, so `path >= p AND path < upper(p)`
# is an index range scan in every database locale. `chunks.vector` has no fixed
# dimension (it depends on the embedder) and is kept in the main heap (STORAGE
# MAIN) because the exact scan reads every vector of a workspace.
_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE TABLE IF NOT EXISTS files (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    workspace    TEXT COLLATE "C" NOT NULL,
    path         TEXT COLLATE "C" NOT NULL,
    size         BIGINT NOT NULL,
    sha256       TEXT NOT NULL,
    content_type TEXT NOT NULL,
    blob_key     TEXT NOT NULL,
    kind         TEXT NOT NULL,
    status       TEXT NOT NULL,
    error        TEXT,
    lines        INTEGER,
    chunks       INTEGER NOT NULL DEFAULT 0,
    embedder     TEXT,
    version      INTEGER NOT NULL DEFAULT 1,
    created_at   DOUBLE PRECISION NOT NULL,
    updated_at   DOUBLE PRECISION NOT NULL,
    metadata     JSONB NOT NULL DEFAULT '{}',
    UNIQUE (workspace, path)
);
CREATE INDEX IF NOT EXISTS files_status ON files (status) WHERE status <> 'ready';
CREATE TABLE IF NOT EXISTS chunks (
    id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    file_id    BIGINT NOT NULL REFERENCES files (id) ON DELETE CASCADE,
    ord        INTEGER NOT NULL,
    start_line INTEGER NOT NULL,
    end_line   INTEGER NOT NULL,
    text       TEXT NOT NULL,
    heading    TEXT NOT NULL,
    tsv        TSVECTOR NOT NULL,
    vector     VECTOR
);
ALTER TABLE chunks ALTER COLUMN vector SET STORAGE MAIN;
CREATE INDEX IF NOT EXISTS chunks_file ON chunks (file_id, ord);
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin (tsv);
CREATE TABLE IF NOT EXISTS file_text (
    file_id BIGINT PRIMARY KEY REFERENCES files (id) ON DELETE CASCADE,
    text    TEXT COLLATE "C" NOT NULL
);
CREATE TABLE IF NOT EXISTS api_keys (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    token_hash   TEXT NOT NULL UNIQUE,
    workspace    TEXT NOT NULL,
    read_only    BOOLEAN NOT NULL,
    created_at   DOUBLE PRECISION NOT NULL,
    last_used_at DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS file_text_trgm ON file_text USING gin (text gin_trgm_ops);
"""
_SCHEMA_LAST = "file_text_trgm"  # created last, in the same transaction as the rest
_SCHEMA_LOCK = 0x6167646F6373  # "agdocs": advisory lock serializing concurrent schema creation

_FILE_COLS = (
    "path, size, sha256, content_type, blob_key, kind, status, error, lines, chunks, "
    "embedder, version, created_at, updated_at, metadata"
)
_HIT_COLS = "c.id, f.path, c.start_line, c.end_line, c.text, c.heading"
_KEY_COLS = "id, name, workspace, read_only, created_at, last_used_at"

# ts_rank weights for the labels D, C, B, A (see `_tsv`).
_RANK_WEIGHTS = [0.1, 0.35, 0.7, 1.0]
_PUNCT = "'" + string.punctuation.replace("'", "''").replace("%", "%%") + "'"
_ASCII_WORD = re.compile(r"[A-Za-z0-9]{3}")
_PAGE = 5000  # candidate paths fetched per round trip by iter_text
_BATCH_FILES, _BATCH_BYTES = 64, 4 << 20  # texts fetched per round trip by iter_text


def _words(expr: str) -> str:
    """SQL turning ASCII punctuation into spaces.

    Otherwise the text search parser keeps `foo/bar.py`, `a@b.c`, `1.2` or
    `/reports/q3-budget.md` as single tokens and their parts are not findable.
    """
    return f"translate({expr}, {_PUNCT}, repeat(' ', {len(string.punctuation)}))"


def _tsv(path: str, heading: str, text: str) -> str:
    """SQL for a chunk's search vector, from SQL expressions for its three fields.

    `english` stems and drops stop words; `simple` keeps every token as written,
    which is what serves non-English words (prefix-matched) and queries made only
    of stop words. Labels: A = path, B = text, C = heading, D = the `simple` copy.
    """
    p, h, t = _words(path), _words(heading), _words(text)
    return (
        f"setweight(to_tsvector('english', {p}), 'A') || "
        f"setweight(to_tsvector('english', {t}), 'B') || "
        f"setweight(to_tsvector('english', {h}), 'C') || "
        f"setweight(to_tsvector('simple', {p} || ' ' || {h} || ' ' || {t}), 'D')"
    )


def _clean(s: str) -> str:
    return s.replace("\x00", "")  # PostgreSQL text cannot hold NUL


def _record(row: tuple) -> FileRecord:
    return FileRecord(
        path=row[0], size=row[1], sha256=row[2], content_type=row[3], blob_key=row[4],
        kind=row[5], status=row[6], error=row[7], lines=row[8], chunks=row[9],
        embedder=row[10], version=row[11], created_at=row[12], updated_at=row[13],
        metadata=row[14] or {},
    )  # fmt: skip


def _like_patterns(literals: list[str] | None) -> list[str]:
    """`ILIKE` patterns every file containing all `literals` (in any ASCII case) matches.

    Only ASCII case folding is the same in every database locale, so a literal
    is cut at non-ASCII cased letters; a piece is used if pg_trgm can extract a
    trigram from it (3 consecutive alphanumerics), else it would force a scan.
    """
    out = []
    for lit in literals or []:
        cut = "".join(c if c.isascii() or c.lower() == c.upper() else "\n" for c in lit)
        for piece in cut.split("\n"):
            if _ASCII_WORD.search(piece) or (len(piece) >= 3 and not piece.isascii()):
                out.append("%" + re.sub(r"([\\%_])", r"\\\1", piece) + "%")
    return out


class PostgresIndex(Index):
    name = "postgres"

    def __init__(self, url: str, *, pool_size: int | None = None):
        try:
            import psycopg
            from pgvector.psycopg import register_vector
            from psycopg.types.json import Jsonb
            from psycopg_pool import ConnectionPool
        except ImportError as e:  # pragma: no cover - depends on the installation
            raise RuntimeError(
                "PostgreSQL support needs: pip install 'agentdocs-server[postgres]'"
            ) from e
        self._jsonb, self._unique_violation = Jsonb, psycopg.errors.UniqueViolation
        with psycopg.connect(url, autocommit=True) as conn:
            self._create_schema(conn)
            # pg_trgm lower-cases with the database locale; where that does not fold
            # ASCII the usual way (Turkic locales) the grep prefilter is unsafe.
            self._prefilter = conn.execute("SELECT lower('AEIOU') = 'aeiou'").fetchone()[0]
        size = pool_size or int(os.environ.get("AGENTDOCS_PG_POOL_SIZE") or 10)
        # Autocommit: reads are single statements, writes open explicit transactions.
        self._pool = ConnectionPool(
            url, min_size=1, max_size=size, kwargs={"autocommit": True},
            configure=register_vector, name="agentdocs", open=True,
        )  # fmt: skip

    @staticmethod
    def _create_schema(conn) -> None:
        """Create the schema once. Replicas starting together wait on an advisory lock."""
        exists = "SELECT to_regclass(%s) IS NOT NULL"
        if conn.execute(exists, (_SCHEMA_LAST,)).fetchone()[0]:
            return  # the common case: no DDL, no table locks
        with conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (_SCHEMA_LOCK,))
            if not conn.execute(exists, (_SCHEMA_LAST,)).fetchone()[0]:
                for stmt in _SCHEMA.split(";\n"):
                    if stmt.strip():
                        conn.execute(stmt)

    # -- connections -------------------------------------------------------
    @contextmanager
    def _write(self) -> Iterator:
        with self._pool.connection() as conn, conn.transaction():
            yield conn

    def _query(self, sql: str, args=()) -> list[tuple]:
        with self._pool.connection() as conn:
            return conn.execute(sql, args).fetchall()

    def close(self) -> None:
        self._pool.close()

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _where(workspace: str, flt: PathFilter) -> tuple[str, list]:
        sql, args = "f.workspace = %s", [workspace]
        if flt.prefix != "/":
            sql += " AND f.path >= %s AND f.path < %s"
            args += [flt.prefix, prefix_upper_bound(flt.prefix)]
        if flt.regex:
            sql += " AND f.path ~ %s"
            args.append(flt.regex)
        return sql, args

    @staticmethod
    def _lock(c, workspace: str, path: str, version: int) -> int | None:
        """Lock the file row if it is still at `version`; writers of one file queue here."""
        row = c.execute(
            "SELECT id FROM files WHERE workspace = %s AND path = %s AND version = %s FOR UPDATE",
            (workspace, path, version),
        ).fetchone()
        return row[0] if row else None

    @staticmethod
    def _drop_content(c, file_id: int) -> None:
        c.execute("DELETE FROM chunks WHERE file_id = %s", (file_id,))
        c.execute("DELETE FROM file_text WHERE file_id = %s", (file_id,))

    # -- files -------------------------------------------------------------
    def put_file(self, workspace: str, rec: FileRecord) -> FileRecord | None:
        meta = self._jsonb(rec.metadata)
        with self._write() as c:
            while True:
                row = c.execute(
                    f"SELECT id, {_FILE_COLS} FROM files WHERE workspace = %s AND path = %s "
                    "FOR UPDATE",
                    (workspace, rec.path),
                ).fetchone()
                if row:
                    old = _record(row[1:])
                    rec.version, rec.created_at = old.version + 1, old.created_at
                    self._drop_content(c, row[0])
                    c.execute(
                        "UPDATE files SET size = %s, sha256 = %s, content_type = %s, "
                        "blob_key = %s, kind = %s, status = %s, error = %s, lines = NULL, "
                        "chunks = 0, embedder = NULL, version = %s, updated_at = %s, "
                        "metadata = %s WHERE id = %s",
                        (rec.size, rec.sha256, rec.content_type, rec.blob_key, rec.kind,
                         rec.status, rec.error, rec.version, rec.updated_at, meta, row[0]),
                    )  # fmt: skip
                    break
                old, rec.version = None, 1
                # A concurrent insert of the same path makes this a no-op once the
                # other transaction commits; the loop then replaces that row.
                if c.execute(
                    f"INSERT INTO files (workspace, {_FILE_COLS}) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, NULL, 0, NULL, 1, %s, %s, %s) "
                    "ON CONFLICT (workspace, path) DO NOTHING",
                    (workspace, rec.path, rec.size, rec.sha256, rec.content_type, rec.blob_key,
                     rec.kind, rec.status, rec.error, rec.created_at, rec.updated_at, meta),
                ).rowcount:  # fmt: skip
                    break
            rec.lines, rec.chunks, rec.embedder = None, 0, None
            return old

    def set_content(
        self, workspace, path, version, *, text, chunks, vectors, embedder, kind, status,
        error=None,
    ) -> bool:  # fmt: skip
        with self._write() as c:
            file_id = self._lock(c, workspace, path, version)
            if file_id is None:
                return False
            self._drop_content(c, file_id)
            lines = None
            if text is not None:
                text = _clean(text)
                c.execute("INSERT INTO file_text (file_id, text) VALUES (%s, %s)", (file_id, text))
                lines = len(split_lines(text))
            c.cursor().executemany(  # one pipelined batch
                "INSERT INTO chunks (file_id, ord, start_line, end_line, text, heading, vector, "
                "tsv) VALUES (%(f)s, %(o)s, %(s)s, %(e)s, %(t)s, %(h)s, %(v)s, "
                f"{_tsv('%(p)s', '%(h)s', '%(t)s')})",
                [
                    {"f": file_id, "o": ch.ord, "s": ch.start_line, "e": ch.end_line,
                     "t": _clean(ch.text), "h": _clean(ch.heading), "p": path,
                     "v": None if vectors is None else np.asarray(vectors[i], dtype=np.float32)}
                    for i, ch in enumerate(chunks)
                ],
            )  # fmt: skip
            c.execute(
                "UPDATE files SET kind = %s, status = %s, error = %s, lines = %s, chunks = %s, "
                "embedder = %s WHERE id = %s",
                (kind, status, error and _clean(error), lines, len(chunks),
                 embedder if vectors is not None else None, file_id),
            )  # fmt: skip
            return True

    def set_vectors(self, workspace, path, version, vectors, embedder) -> bool:
        with self._write() as c:
            file_id = self._lock(c, workspace, path, version)
            if file_id is None:
                return False
            ids = c.execute(
                "SELECT id FROM chunks WHERE file_id = %s ORDER BY ord", (file_id,)
            ).fetchall()
            if len(ids) != len(vectors):
                return False
            c.cursor().executemany(
                "UPDATE chunks SET vector = %s WHERE id = %s",
                [(np.asarray(v, dtype=np.float32), i) for v, (i,) in zip(vectors, ids)],
            )
            c.execute("UPDATE files SET embedder = %s WHERE id = %s", (embedder, file_id))
            return True

    def get_file(self, workspace, path) -> FileRecord | None:
        rows = self._query(
            f"SELECT {_FILE_COLS} FROM files WHERE workspace = %s AND path = %s", (workspace, path)
        )
        return _record(rows[0]) if rows else None

    def get_text(self, workspace, path) -> str | None:
        rows = self._query(
            "SELECT t.text FROM files f JOIN file_text t ON t.file_id = f.id "
            "WHERE f.workspace = %s AND f.path = %s",
            (workspace, path),
        )
        return rows[0][0] if rows else None

    def get_chunks(self, workspace, path) -> list[Chunk]:
        rows = self._query(
            "SELECT c.ord, c.start_line, c.end_line, c.text, c.heading FROM files f "
            "JOIN chunks c ON c.file_id = f.id WHERE f.workspace = %s AND f.path = %s "
            "ORDER BY c.ord",
            (workspace, path),
        )
        return [Chunk(*r) for r in rows]

    def list_files(self, workspace, flt, *, limit=1000, offset=0, order="path"):
        where, args = self._where(workspace, flt)
        order_sql = "f.updated_at DESC, f.path" if order == "updated" else "f.path"
        rows = self._query(
            f"SELECT {_FILE_COLS} FROM files f WHERE {where} "
            f"ORDER BY {order_sql} LIMIT %s OFFSET %s",
            (*args, limit, offset),
        )
        return [_record(r) for r in rows]

    def list_dir(self, workspace, prefix) -> list[DirEntry]:
        rows = self._query(
            """
            SELECT name, COUNT(*), SUM(size)::bigint, MAX(updated_at), MAX(kind), MAX(lines),
                   MAX(status)
            FROM (SELECT CASE WHEN strpos(substr(path, %(n)s), '/') > 0
                              THEN substr(path, %(n)s, strpos(substr(path, %(n)s), '/'))
                              ELSE substr(path, %(n)s) END AS name,
                         size, updated_at, kind, lines, status
                  FROM files WHERE workspace = %(ws)s AND path >= %(lo)s AND path < %(hi)s) s
            GROUP BY name ORDER BY name
            """,
            {"n": len(prefix) + 1, "ws": workspace, "lo": prefix, "hi": prefix_upper_bound(prefix)},
        )
        out = []
        for name, count, size, updated, kind, lines, status in rows:
            if name.endswith("/"):
                out.append(DirEntry(name[:-1], prefix + name[:-1], True, size, count, updated))
            else:
                out.append(
                    DirEntry(name, prefix + name, False, size, 1, updated, kind, lines, status)
                )
        return out

    def delete_file(self, workspace, path) -> FileRecord | None:
        rows = self._query(  # chunks and text go with it (ON DELETE CASCADE)
            f"DELETE FROM files WHERE workspace = %s AND path = %s RETURNING {_FILE_COLS}",
            (workspace, path),
        )
        return _record(rows[0]) if rows else None

    def move_file(self, workspace, src, dst) -> FileRecord:
        with self._write() as c:
            # Lock both ends in path order so two opposite moves cannot deadlock.
            found = c.execute(
                "SELECT path, id FROM files WHERE workspace = %s AND path IN (%s, %s) "
                "ORDER BY path FOR UPDATE",
                (workspace, src, dst),
            ).fetchall()
            ids = dict(found)
            if src not in ids:
                raise NotFound(f"no such file: {src}")
            if dst in ids:
                raise Conflict(f"destination already exists: {dst}")
            try:
                row = c.execute(
                    f"UPDATE files SET path = %s WHERE id = %s RETURNING {_FILE_COLS}",
                    (dst, ids[src]),
                ).fetchone()
            except self._unique_violation:  # created concurrently, after the check above
                raise Conflict(f"destination already exists: {dst}") from None
            c.execute(  # the path is part of every chunk's search vector
                f"UPDATE chunks SET tsv = {_tsv('%(p)s', 'heading', 'text')} WHERE file_id = %(f)s",
                {"p": dst, "f": ids[src]},
            )
            return _record(row)

    # -- retrieval ---------------------------------------------------------
    def _tsqueries(self, conn, query: str) -> list[str]:
        """The query as tsquery terms; any one of them may match (OR semantics).

        PostgreSQL does the normalization, the user's text only ever travels as a
        parameter. Stop words are dropped unless the query has nothing else.
        """
        words, phrases = query_terms(query)
        # Prefix-match non-ASCII words: no stemmer or segmenter here knows them.
        terms = [(w.replace("_", " "), not w.isascii()) for w in words]
        terms = [(f"'{w}':*", True) if prefix else (w, False) for w, prefix in terms]
        terms += [(p.replace("_", " "), False) for p in phrases]
        if not terms:
            return []
        rows = conn.execute(
            "SELECT CASE WHEN p THEN to_tsquery('simple', x) "
            "            ELSE phraseto_tsquery('english', x) END::text, "
            "       CASE WHEN p THEN to_tsquery('simple', x) "
            "            ELSE phraseto_tsquery('simple', x) END::text "
            "FROM unnest(%s::text[], %s::bool[]) AS t (x, p)",
            ([t for t, _ in terms], [p for _, p in terms]),
        ).fetchall()
        stemmed = [e for e, _ in rows if e]
        return list(dict.fromkeys(stemmed or [s for _, s in rows if s]))

    def search_keyword(self, workspace, query, flt, limit) -> list[ChunkHit]:
        """Rank matching chunks by sum(ts_rank(term) * idf(term)).

        `ts_rank` alone knows nothing about term rarity, so with OR semantics a
        chunk repeating a common word would beat the one chunk holding the rare
        word. Rarity is measured among the matching chunks themselves:
        idf = ln(1 + matches / matches containing the term).
        """
        where, args = self._where(workspace, flt)
        with self._pool.connection() as conn:
            terms = self._tsqueries(conn, query)
            if not terms:
                return []
            rows = conn.execute(
                f"""
                WITH hit AS MATERIALIZED (
                    SELECT c.id, c.tsv FROM chunks c JOIN files f ON f.id = c.file_id
                    WHERE c.tsv @@ %s::tsquery AND {where}
                ), scored AS (
                    SELECT h.id, ts_rank(%s::float4[], h.tsv, t.q, 1) AS rank,
                           count(*) OVER (PARTITION BY t.q) AS df
                    FROM hit h JOIN unnest(%s::text[]::tsquery[]) AS t (q) ON h.tsv @@ t.q
                ), top AS (
                    SELECT id, GREATEST(sum(rank * ln(1 + (SELECT count(*) FROM hit)::float8 / df)),
                                        1e-9) AS score
                    FROM scored GROUP BY id ORDER BY score DESC, id LIMIT %s
                )
                SELECT {_HIT_COLS}, top.score
                FROM top JOIN chunks c ON c.id = top.id JOIN files f ON f.id = c.file_id
                ORDER BY top.score DESC, c.id
                """,
                (" | ".join(f"({t})" for t in terms), *args, _RANK_WEIGHTS, terms, limit),
            ).fetchall()
        return [ChunkHit(*r) for r in rows]

    def search_vector(self, workspace, vector, embedder, flt, limit) -> list[ChunkHit]:
        """Exact cosine search over the chunks `embedder` produced (see docs/postgres.md)."""
        where, args = self._where(workspace, flt)
        q = np.asarray(vector, dtype=np.float32)
        rows = self._query(
            f"SELECT {_HIT_COLS}, 1 - (c.vector <=> %s) AS score "
            "FROM files f JOIN chunks c ON c.file_id = f.id "
            f"WHERE {where} AND f.embedder = %s AND vector_dims(c.vector) = %s "
            "ORDER BY c.vector <=> %s, c.id LIMIT %s",
            (q, *args, embedder, len(q), q, limit),
        )
        return [ChunkHit(*r) for r in rows]

    def iter_text(self, workspace, flt, literals=None) -> Iterator[tuple[str, str]]:
        """Keyset pagination: no transaction or connection is held between yields."""
        where, args = self._where(workspace, flt)
        patterns = _like_patterns(literals) if self._prefilter else []
        sql = "SELECT f.id, f.path, f.size FROM files f"
        if patterns:
            sql += " JOIN file_text t ON t.file_id = f.id"
            where += " AND t.text ILIKE %s" * len(patterns)
        else:
            where += " AND f.lines IS NOT NULL"
        sql += f" WHERE {where} AND f.path > %s ORDER BY f.path LIMIT %s"
        after = ""  # sorts before every path
        while True:
            page = self._query(sql, (*args, *patterns, after, _PAGE))
            start = 0
            while start < len(page):
                end, size = start + 1, page[start][2]
                while end < min(len(page), start + _BATCH_FILES) and size < _BATCH_BYTES:
                    size += page[end][2]
                    end += 1
                texts = dict(
                    self._query(
                        "SELECT file_id, text FROM file_text WHERE file_id = ANY(%s)",
                        ([r[0] for r in page[start:end]],),
                    )
                )
                for file_id, path, _ in page[start:end]:
                    if file_id in texts:  # else: deleted or replaced meanwhile
                        yield path, texts.pop(file_id)
                start = end
            if len(page) < _PAGE:
                return
            after = page[-1][1]

    # -- maintenance -------------------------------------------------------
    def files_to_embed(self, embedder, limit=100) -> list[tuple[str, str]]:
        return self._query(
            "SELECT workspace, path FROM files WHERE status = %s AND chunks > 0 "
            "AND embedder IS DISTINCT FROM %s LIMIT %s",
            (READY, embedder, limit),
        )

    def pending_files(self, limit=1000) -> list[tuple[str, str]]:
        return self._query(
            "SELECT workspace, path FROM files WHERE status = 'pending' LIMIT %s", (limit,)
        )

    def stats(self, workspace) -> dict:
        with self._pool.connection() as conn:
            files, size, chunks, pending, failed = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(size), 0)::bigint, "
                "COALESCE(SUM(chunks), 0)::bigint, COUNT(*) FILTER (WHERE status = 'pending'), "
                "COUNT(*) FILTER (WHERE status = 'failed') FROM files WHERE workspace = %s",
                (workspace,),
            ).fetchone()
            embedded = conn.execute(
                "SELECT COUNT(*) FROM chunks c JOIN files f ON f.id = c.file_id "
                "WHERE f.workspace = %s AND c.vector IS NOT NULL",
                (workspace,),
            ).fetchone()[0]
        return {"files": files, "bytes": size, "chunks": chunks, "embedded_chunks": embedded,
                "pending": pending, "failed": failed}  # fmt: skip

    def workspaces(self) -> list[str]:
        return [r[0] for r in self._query("SELECT DISTINCT workspace FROM files ORDER BY 1")]

    # -- API keys ----------------------------------------------------------
    def create_key(self, key: ApiKey, token_hash: str) -> None:
        self._query(
            "INSERT INTO api_keys (id, name, token_hash, workspace, read_only, created_at) "
            "VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
            (key.id, key.name, token_hash, key.workspace, key.read_only, key.created_at),
        )

    def find_key(self, token_hash: str) -> ApiKey | None:
        rows = self._query(
            f"SELECT {_KEY_COLS} FROM api_keys WHERE token_hash = %s", (token_hash,)
        )
        return ApiKey(*rows[0]) if rows else None

    def list_keys(self) -> list[ApiKey]:
        return [
            ApiKey(*r)
            for r in self._query(f"SELECT {_KEY_COLS} FROM api_keys ORDER BY created_at")
        ]

    def delete_key(self, key_id: str) -> bool:
        return bool(self._query("DELETE FROM api_keys WHERE id = %s RETURNING id", (key_id,)))
