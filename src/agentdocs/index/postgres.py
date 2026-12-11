"""Scale-out index on PostgreSQL: many stateless app replicas, one database.

- lexical ranking: `tsvector` + GIN, scored with `ts_rank` weighted by term rarity
- semantic ranking: pgvector, exact cosine scan over the vectors in scope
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
from .base import Index, has_odd_case, query_terms

# Notes on the schema:
# - `COLLATE "C"` compares bytewise, so `path >= p AND path < upper_bound(p)` is
#   an index range scan in every database locale, and `lower()` folds ASCII only.
# - The `agentdocs` text search configuration is `english` minus the stop word
#   list: everything is stemmed and indexed, as with SQLite's porter tokenizer.
# - Ranking reads the `tsv` of every matching chunk and vector search reads every
#   vector in scope. Both are kept in their heap rows (STORAGE MAIN) instead of
#   TOAST, and vectors in a narrow table of their own, which makes those scans
#   several times faster. `vector` has no fixed dimension: it depends on the
#   embedder, and two embedders coexist while files are re-embedded.
_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
DO $$ BEGIN
    IF NOT EXISTS (SELECT FROM pg_ts_config
                   WHERE cfgname = 'agentdocs' AND pg_ts_config_is_visible(oid)) THEN
        CREATE TEXT SEARCH DICTIONARY agentdocs_stem (TEMPLATE = snowball, LANGUAGE = english);
        CREATE TEXT SEARCH CONFIGURATION agentdocs (COPY = english);
        ALTER TEXT SEARCH CONFIGURATION agentdocs
            ALTER MAPPING REPLACE english_stem WITH agentdocs_stem;
    END IF;
END $$;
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
    odd_case     BOOLEAN NOT NULL DEFAULT false,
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
    tsv        TSVECTOR NOT NULL
);
ALTER TABLE chunks ALTER COLUMN tsv SET STORAGE MAIN;
CREATE INDEX IF NOT EXISTS chunks_file ON chunks (file_id, ord);
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin (tsv);
CREATE TABLE IF NOT EXISTS chunk_vectors (
    file_id BIGINT NOT NULL REFERENCES files (id) ON DELETE CASCADE,
    ord     INTEGER NOT NULL,
    vector  VECTOR NOT NULL,
    PRIMARY KEY (file_id, ord)
);
ALTER TABLE chunk_vectors ALTER COLUMN vector SET STORAGE MAIN;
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
CREATE INDEX IF NOT EXISTS file_text_trgm ON file_text USING gin (lower(text) gin_trgm_ops);
"""
_SCHEMA_LAST = "file_text_trgm"  # created last, in the same transaction as the rest
_SCHEMA_LOCK = 0x6167646F6373  # "agdocs": advisory lock serializing concurrent schema creation

_FILE_COLS = (
    "path, size, sha256, content_type, blob_key, kind, status, error, lines, chunks, "
    "embedder, version, created_at, updated_at, metadata"
)
_HIT_COLS = "c.id, f.path, c.start_line, c.end_line, c.text, c.heading"
_KEY_COLS = "id, name, workspace, read_only, created_at, last_used_at"

_RANK_WEIGHTS = [0.1, 0.35, 0.7, 1.0]  # ts_rank weights of the labels D, C, B, A (see `_tsv`)
_PUNCT = "'" + string.punctuation.replace("'", "''").replace("%", "%%") + "'"
_PAGE = 5000  # files iter_text looks up per round trip; also the most the trigram index may return
_BATCH_FILES, _BATCH_BYTES = 64, 4 << 20  # texts iter_text fetches per round trip


def _words(expr: str) -> str:
    """SQL turning ASCII punctuation into spaces (and ASCII letters to lower case).

    Otherwise the text search parser keeps `foo/bar.py`, `a@b.c`, `1.2` or
    `/reports/q3-budget.md` as single tokens and their parts are not findable.
    Lower-casing here keeps ASCII words out of the database locale's hands.
    """
    lowered = f'lower({expr} COLLATE "C")'
    return f"translate({lowered}, {_PUNCT}, repeat(' ', {len(string.punctuation)}))"


def _tsv(path: str, heading: str, text: str) -> str:
    """SQL for a chunk's search vector, given SQL expressions for its three fields.

    The labels let ts_rank weight a match by where it is: A = path, B = text,
    C = heading. Every chunk carries its file's path, so files are found by name.
    """
    return (
        f"setweight(to_tsvector('agentdocs', {_words(path)}), 'A') || "
        f"setweight(to_tsvector('agentdocs', {_words(text)}), 'B') || "
        f"setweight(to_tsvector('agentdocs', {_words(heading)}), 'C')"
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


def _like_patterns(literals: list[str] | None, wide: bool) -> list[str]:
    """`LIKE` patterns that `lower(text)` of every text containing all `literals` matches.

    The index holds `lower(text)` with ASCII-only folding (`COLLATE "C"`), the
    one folding that is the same in every database locale, so literals are cut
    at non-ASCII cased letters. A piece is used if pg_trgm can take a trigram
    from it, i.e. it has three alphanumerics in a row (non-ASCII ones count only
    if `wide`); any other pattern would make the index return every row.
    """
    trigram = re.compile(r"[^\W_]{3}", 0 if wide else re.ASCII)
    out = []
    for lit in literals or []:
        cut = "".join(c if c.isascii() or c.lower() == c.upper() else "\n" for c in lit)
        for piece in cut.lower().split("\n"):
            if trigram.search(piece):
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
            try:
                self._create_schema(conn)
            except (psycopg.errors.FeatureNotSupported, psycopg.errors.InsufficientPrivilege) as e:
                raise RuntimeError(
                    f"cannot set up the PostgreSQL schema ({str(e).splitlines()[0]}): the "
                    "`vector` (pgvector) and `pg_trgm` extensions must be installed, and created "
                    "by a superuser if this role may not; see docs/postgres.md"
                ) from e
            # Whether pg_trgm indexes non-ASCII letters depends on the database locale.
            self._trgm_wide = conn.execute(
                "SELECT show_trgm('\uac00\uac01\uac02') <> '{}'"
            ).fetchone()[0]

        def configure(conn) -> None:
            # The write paths rely on READ COMMITTED: a writer that waited for a row
            # lock sees what the transaction it waited for has committed.
            conn.isolation_level = psycopg.IsolationLevel.READ_COMMITTED
            register_vector(conn)  # numpy arrays <-> `vector`

        size = pool_size or int(os.environ.get("AGENTDOCS_PG_POOL_SIZE") or 10)
        # Autocommit: reads are single statements, writes open explicit transactions.
        # No server-side prepared statements: their generic plans cannot know how
        # selective a tsquery or a path range is and were up to 80x slower.
        self._pool = ConnectionPool(
            url, min_size=1, max_size=size, configure=configure, name="agentdocs", open=True,
            kwargs={"autocommit": True, "prepare_threshold": None},
        )  # fmt: skip

    @staticmethod
    def _create_schema(conn) -> None:
        """Create the schema once; replicas starting together queue on an advisory lock."""
        exists = (
            f"SELECT to_regclass(quote_ident(current_schema()) || '.{_SCHEMA_LAST}') IS NOT NULL"
        )
        if conn.execute(exists).fetchone()[0]:
            return  # the usual case: no DDL, no table locks
        with conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (_SCHEMA_LOCK,))
            if not conn.execute(exists).fetchone()[0]:
                conn.execute(_SCHEMA)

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
        """Lock the file's row if it is still at `version`; writers of one file queue here."""
        row = c.execute(
            "SELECT id FROM files WHERE workspace = %s AND path = %s AND version = %s FOR UPDATE",
            (workspace, path, version),
        ).fetchone()
        return row[0] if row else None

    @staticmethod
    def _put_vectors(c, file_id: int, ords: list[int], vectors: np.ndarray) -> None:
        c.cursor().executemany(  # executemany sends one pipelined batch
            "INSERT INTO chunk_vectors (file_id, ord, vector) VALUES (%s, %s, %s)",
            [(file_id, o, np.asarray(vectors[i], dtype=np.float32)) for i, o in enumerate(ords)],
        )

    @staticmethod
    def _drop_content(c, file_id: int) -> None:
        for table in ("chunks", "chunk_vectors", "file_text"):
            c.execute(f"DELETE FROM {table} WHERE file_id = %s", (file_id,))

    # -- files -------------------------------------------------------------
    def put_file(self, workspace, rec, *, expect_version=None) -> FileRecord | None:
        meta = self._jsonb(rec.metadata)
        with self._write() as c:
            while True:
                row = c.execute(
                    f"SELECT id, {_FILE_COLS} FROM files WHERE workspace = %s AND path = %s "
                    "FOR UPDATE",
                    (workspace, rec.path),
                ).fetchone()
                if expect_version is not None and (not row or row[12] != expect_version):
                    raise Conflict(
                        f"{rec.path} was changed by someone else; read it again and retry"
                    )
                if row:
                    old = _record(row[1:])
                    rec.version, rec.created_at = old.version + 1, old.created_at
                    self._drop_content(c, row[0])
                    c.execute(
                        "UPDATE files SET size = %s, sha256 = %s, content_type = %s, "
                        "blob_key = %s, kind = %s, status = %s, error = %s, lines = NULL, "
                        "chunks = 0, embedder = NULL, odd_case = false, version = %s, "
                        "updated_at = %s, metadata = %s WHERE id = %s",
                        (rec.size, rec.sha256, rec.content_type, rec.blob_key, rec.kind,
                         rec.status, rec.error, rec.version, rec.updated_at, meta, row[0]),
                    )  # fmt: skip
                    break
                old, rec.version = None, 1
                # If another transaction is inserting the same path this waits for it
                # and then inserts nothing; the next round replaces that row instead.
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
            c.cursor().executemany(
                "INSERT INTO chunks (file_id, ord, start_line, end_line, text, heading, tsv) "
                "VALUES (%(f)s, %(o)s, %(s)s, %(e)s, %(t)s, %(h)s, "
                f"{_tsv('%(p)s', '%(h)s', '%(t)s')})",
                [
                    {"f": file_id, "o": ch.ord, "s": ch.start_line, "e": ch.end_line,
                     "t": _clean(ch.text), "h": _clean(ch.heading), "p": path}
                    for ch in chunks
                ],
            )  # fmt: skip
            if vectors is not None:
                self._put_vectors(c, file_id, [ch.ord for ch in chunks], vectors)
            c.execute(
                "UPDATE files SET kind = %s, status = %s, error = %s, lines = %s, chunks = %s, "
                "embedder = %s, odd_case = %s WHERE id = %s",
                (kind, status, error and _clean(error), lines, len(chunks),
                 embedder if vectors is not None else None, has_odd_case(text), file_id),
            )  # fmt: skip
            return True

    def set_vectors(self, workspace, path, version, vectors, embedder) -> bool:
        with self._write() as c:
            file_id = self._lock(c, workspace, path, version)
            if file_id is None:
                return False
            ords = c.execute(
                "SELECT ord FROM chunks WHERE file_id = %s ORDER BY ord", (file_id,)
            ).fetchall()
            if len(ords) != len(vectors):
                return False
            c.execute("DELETE FROM chunk_vectors WHERE file_id = %s", (file_id,))
            self._put_vectors(c, file_id, [o for (o,) in ords], vectors)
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
        rows = self._query(  # chunks, vectors and text go with it (ON DELETE CASCADE)
            f"DELETE FROM files WHERE workspace = %s AND path = %s RETURNING {_FILE_COLS}",
            (workspace, path),
        )
        return _record(rows[0]) if rows else None

    def move_file(self, workspace, src, dst) -> FileRecord:
        with self._write() as c:
            # Lock both ends in path order so that two opposite moves cannot deadlock.
            ids = dict(
                c.execute(
                    "SELECT path, id FROM files WHERE workspace = %s AND path IN (%s, %s) "
                    "ORDER BY path FOR UPDATE",
                    (workspace, src, dst),
                ).fetchall()
            )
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

    def move_dir(self, workspace, src, dst) -> int:
        with self._write() as c:
            try:
                ids = c.execute(
                    "UPDATE files SET path = %s || substr(path, %s) "
                    "WHERE workspace = %s AND path >= %s AND path < %s RETURNING id",
                    (dst, len(src) + 1, workspace, src + "/", prefix_upper_bound(src + "/")),
                ).fetchall()
            except self._unique_violation:
                raise Conflict(f"a file already exists under {dst}") from None
            if ids:
                c.execute(  # the path is part of every chunk's search vector
                    f"UPDATE chunks c SET tsv = {_tsv('f.path', 'c.heading', 'c.text')} "
                    "FROM files f WHERE f.id = c.file_id AND f.id = ANY(%s)",
                    ([i for (i,) in ids],),
                )
            return len(ids)

    # -- retrieval ---------------------------------------------------------
    @staticmethod
    def _tsqueries(conn, query: str) -> list[str]:
        """The query as tsquery terms, any of which may match (OR semantics).

        PostgreSQL normalizes the terms and the user's text only ever travels as
        a parameter, so no input can break the query. Words go through `english`,
        which drops stop words, unless nothing else is left; a quoted phrase must
        match word for word.
        """
        words, phrases = query_terms(query)
        # Prefix-match non-ASCII words: no stemmer or segmenter here knows them.
        terms = [(f"'{w}':*", "prefix") if not w.isascii() else (w, "word") for w in words]
        terms += [(p, "phrase") for p in phrases]
        if not terms:
            return []
        rows = conn.execute(
            "SELECT CASE kind WHEN 'word' THEN phraseto_tsquery('english', x) "
            "                 WHEN 'prefix' THEN to_tsquery('agentdocs', x) "
            "                 ELSE phraseto_tsquery('agentdocs', x) END::text, "
            "       CASE kind WHEN 'word' THEN phraseto_tsquery('agentdocs', x)::text END "
            "FROM unnest(%s::text[], %s::text[]) AS t (x, kind)",
            ([t.replace("_", " ") for t, _ in terms], [kind for _, kind in terms]),
        ).fetchall()
        found = [term for term, _ in rows if term] or [stop for _, stop in rows if stop]
        return list(dict.fromkeys(found))

    def search_keyword(self, workspace, query, flt, limit) -> list[ChunkHit]:
        """Rank matching chunks by sum(ts_rank(term) * idf(term)), a BM25-like score.

        ts_rank knows nothing about term rarity, so on its own a chunk repeating a
        common word would tie with the one chunk that has the rare word. Rarity
        is measured among the matching chunks: idf = ln(1 + matches / matches
        containing the term). `r[i]` is the chunk's rank for term i, NULL if absent.
        """
        where, args = self._where(workspace, flt)
        with self._pool.connection() as conn:
            terms = self._tsqueries(conn, query)
            if not terms:
                return []
            n = range(1, len(terms) + 1)
            rank = "CASE WHEN c.tsv @@ q.t[{0}] THEN ts_rank(q.w, c.tsv, q.t[{0}], 1) END"
            idf = "ln(1 + count(*)::float8 / NULLIF(count(r[{0}]), 0))"
            rows = conn.execute(
                f"""
                WITH hit AS MATERIALIZED (
                    SELECT c.id, ARRAY[{", ".join(rank.format(i) for i in n)}] AS r
                    FROM (SELECT %s::text[]::tsquery[] AS t, %s::tsquery AS m, %s::real[] AS w) q,
                         chunks c JOIN files f ON f.id = c.file_id
                    WHERE c.tsv @@ q.m AND {where}
                ), top AS (
                    SELECT id, {" + ".join(f"COALESCE(r[{i}] * idf[{i}], 0)" for i in n)} AS score
                    FROM hit, (SELECT ARRAY[{", ".join(idf.format(i) for i in n)}] AS idf FROM hit) i
                    ORDER BY score DESC, id LIMIT %s
                )
                SELECT {_HIT_COLS}, top.score
                FROM top JOIN chunks c ON c.id = top.id JOIN files f ON f.id = c.file_id
                ORDER BY top.score DESC, c.id
                """,
                (terms, " | ".join(f"({t})" for t in terms), _RANK_WEIGHTS, *args, limit),
            ).fetchall()
        return [ChunkHit(*r) for r in rows]

    def search_vector(self, workspace, vector, embedder, flt, limit) -> list[ChunkHit]:
        """Exact cosine search over the vectors `embedder` produced (see docs/postgres.md)."""
        where, args = self._where(workspace, flt)
        q = np.asarray(vector, dtype=np.float32)
        rows = self._query(
            f"""
            SELECT {_HIT_COLS}, top.score
            FROM (SELECT v.file_id, v.ord, 1 - (v.vector <=> %s) AS score
                  FROM files f JOIN chunk_vectors v ON v.file_id = f.id
                  WHERE {where} AND f.embedder = %s AND vector_dims(v.vector) = %s
                  ORDER BY v.vector <=> %s, v.file_id, v.ord LIMIT %s) top
            JOIN chunks c ON c.file_id = top.file_id AND c.ord = top.ord
            JOIN files f ON f.id = c.file_id
            ORDER BY top.score DESC, c.id
            """,
            (q, *args, embedder, len(q), q, limit),
        )
        return [ChunkHit(*r) for r in rows]

    def iter_text(self, workspace, flt, literals=None, *, odd_case=False):
        """Stream texts in path order; no transaction or connection is held between yields."""
        where, args = self._where(workspace, flt)
        patterns = _like_patterns(literals, self._trgm_wide)
        if patterns:
            with self._write() as c:
                # The planner ignores the cost of de-TOASTing a text to evaluate LIKE and
                # would rather read every text than use the trigram index: leave it no
                # choice. The LIMIT bounds the work when the literals are common.
                c.execute("SET LOCAL enable_seqscan = off")
                c.execute("SET LOCAL enable_indexscan = off")
                likes = " AND ".join(["lower(text) LIKE %s"] * len(patterns))
                ids = c.execute(
                    f"SELECT file_id FROM file_text WHERE {likes} LIMIT %s", (*patterns, _PAGE + 1)
                ).fetchall()
            if len(ids) <= _PAGE:  # few files (in any workspace) contain the literals
                yield from self._texts(
                    self._query(
                        "SELECT f.id, f.path, f.size FROM files f "
                        f"WHERE (f.id = ANY(%s) OR (%s AND f.odd_case)) AND {where} "
                        "ORDER BY f.path",
                        ([i for (i,) in ids], odd_case, *args),
                    )
                )
                return
        # No usable literal, or too common for the index to help: walk the files in
        # path order (keyset pagination) and leave the matching to the caller.
        after = ""
        while True:
            page = self._query(
                f"SELECT f.id, f.path, f.size FROM files f WHERE {where} "
                "AND f.lines IS NOT NULL AND f.path > %s ORDER BY f.path LIMIT %s",
                (*args, after, _PAGE),
            )
            yield from self._texts(page)
            if len(page) < _PAGE:
                return
            after = page[-1][1]

    def _texts(self, files: list[tuple]) -> Iterator[tuple[str, str]]:
        """Yield `(path, text)` for `(id, path, size)` rows, a few MB per round trip."""
        start = 0
        while start < len(files):
            end, size = start + 1, files[start][2]
            while end < min(len(files), start + _BATCH_FILES) and size < _BATCH_BYTES:
                size += files[end][2]
                end += 1
            texts = dict(
                self._query(
                    "SELECT file_id, text FROM file_text WHERE file_id = ANY(%s)",
                    ([f[0] for f in files[start:end]],),
                )
            )
            for file_id, path, _ in files[start:end]:
                if file_id in texts:  # else it was deleted or replaced meanwhile
                    yield path, texts.pop(file_id)
            start = end

    # -- maintenance -------------------------------------------------------
    def files_to_embed(self, embedder, limit=100) -> list[tuple[str, str]]:
        return self._query(  # newest first: fresh uploads do not queue behind a long backlog
            "SELECT workspace, path FROM files WHERE status = %s AND chunks > 0 "
            "AND embedder IS DISTINCT FROM %s ORDER BY id DESC LIMIT %s",
            (READY, embedder, limit),
        )

    def pending_files(self, limit=1000) -> list[tuple[str, str]]:
        return self._query(
            "SELECT workspace, path FROM files WHERE status = 'pending' ORDER BY id DESC LIMIT %s",
            (limit,),
        )

    def stats(self, workspace) -> dict:
        files, size, chunks, pending, failed, embedded = self._query(
            "SELECT COUNT(*), COALESCE(SUM(size), 0)::bigint, COALESCE(SUM(chunks), 0)::bigint, "
            "COUNT(*) FILTER (WHERE status = 'pending'), COUNT(*) FILTER (WHERE status = 'failed'), "
            "(SELECT COUNT(*) FROM chunk_vectors v JOIN files f ON f.id = v.file_id "
            " WHERE f.workspace = %s) FROM files WHERE workspace = %s",
            (workspace, workspace),
        )[0]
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
        rows = self._query(f"SELECT {_KEY_COLS} FROM api_keys WHERE token_hash = %s", (token_hash,))
        return ApiKey(*rows[0]) if rows else None

    def list_keys(self) -> list[ApiKey]:
        rows = self._query(f"SELECT {_KEY_COLS} FROM api_keys ORDER BY created_at")
        return [ApiKey(*r) for r in rows]

    def delete_key(self, key_id: str) -> bool:
        return bool(self._query("DELETE FROM api_keys WHERE id = %s RETURNING id", (key_id,)))
