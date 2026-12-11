"""Embedded index on SQLite: zero setup, one file, good to ~1M chunks.

- lexical ranking: FTS5 with BM25 (`chunks_fts`)
- semantic ranking: unit vectors stored as BLOBs, scanned with numpy
- grep prefilter: FTS5 trigram index over whole-file text (`file_text`)

WAL mode gives many concurrent readers and one writer, across threads and
processes. Beyond one node, switch `AGENTDOCS_DATABASE_URL` to PostgreSQL.
"""

from __future__ import annotations

import functools
import json
import re
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import regex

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

# Ids are AUTOINCREMENT: an id is never handed out twice, so a reader that
# holds one across statements can never be shown another file's rows.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace    TEXT NOT NULL,
    path         TEXT NOT NULL,
    size         INTEGER NOT NULL,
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
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL,
    metadata     TEXT NOT NULL DEFAULT '{}',
    odd_case     INTEGER NOT NULL DEFAULT 0,
    UNIQUE (workspace, path)
);
CREATE INDEX IF NOT EXISTS files_status ON files (status) WHERE status != 'ready';
CREATE TABLE IF NOT EXISTS chunks (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id    INTEGER NOT NULL,
    ord        INTEGER NOT NULL,
    start_line INTEGER NOT NULL,
    end_line   INTEGER NOT NULL,
    vector     BLOB
);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks (file_id, ord);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, heading, path, ws, tokenize = 'porter unicode61 remove_diacritics 2'
);
CREATE TABLE IF NOT EXISTS workspaces (name TEXT PRIMARY KEY, version INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS api_keys (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    token_hash   TEXT NOT NULL UNIQUE,
    workspace    TEXT NOT NULL,
    read_only    INTEGER NOT NULL,
    created_at   REAL NOT NULL,
    last_used_at REAL
);
"""

# Whole-file text, preferably behind a trigram index (SQLite >= 3.34). The
# plain-table fallback answers the same queries by scanning.
_FILE_TEXT_DDL = (
    "CREATE VIRTUAL TABLE file_text USING fts5(text, tokenize = 'trigram', detail = 'none')",
    "CREATE VIRTUAL TABLE file_text USING fts5(text, tokenize = 'trigram')",
    "CREATE TABLE file_text (text TEXT NOT NULL)",
)

_FILE_COLS = (
    "path, size, sha256, content_type, blob_key, kind, status, error, lines, chunks, "
    "embedder, version, created_at, updated_at, metadata"
)
_BM25 = "bm25(chunks_fts, 1.0, 0.5, 1.5, 0.0)"  # text, heading, path, ws
_LIKE_WILDCARDS = re.compile(r"[%_]")


_MAX_IDLE = 8  # pooled connections kept open between requests
_REGEXP_TIMEOUT = 0.2  # seconds per path; glob regexes can backtrack badly


@functools.lru_cache(maxsize=256)
def _matcher(pattern: str):
    """A compiled path regex. `re` is the fastest; patterns with several
    unbounded quantifiers can backtrack badly, so those run under a timeout."""
    if pattern.count("*") + pattern.count(",}") <= 2:
        return re.compile(pattern).search
    rx = regex.compile(pattern)

    def search(value: str):
        try:
            return rx.search(value, timeout=_REGEXP_TIMEOUT)
        except TimeoutError:
            return None

    return search


def _regexp(pattern: str, value: str | None) -> bool:
    return value is not None and _matcher(pattern)(value) is not None


def _record(row: sqlite3.Row | tuple) -> FileRecord:
    return FileRecord(
        path=row[0], size=row[1], sha256=row[2], content_type=row[3], blob_key=row[4],
        kind=row[5], status=row[6], error=row[7], lines=row[8], chunks=row[9],
        embedder=row[10], version=row[11], created_at=row[12], updated_at=row[13],
        metadata=json.loads(row[14] or "{}"),
    )  # fmt: skip


class SqliteIndex(Index):
    name = "sqlite"

    def __init__(self, path: str):
        self.path = path
        self._memory = path == ":memory:"
        self._idle: list[sqlite3.Connection] = []
        self._closed = False
        self._lock = threading.RLock()  # guards _idle, the vector cache and (in-memory) the DB
        self._vcache: dict[tuple[str, str], tuple[int, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._shared = self._connect() if self._memory else None
        with self._write() as c:
            for stmt in _SCHEMA.split(";\n"):
                if stmt.strip():
                    c.execute(stmt)
            if not c.execute("SELECT 1 FROM sqlite_master WHERE name = 'file_text'").fetchone():
                for ddl in _FILE_TEXT_DDL:
                    try:
                        c.execute(ddl)
                        break
                    except sqlite3.OperationalError:
                        continue
            if "odd_case" not in {r[1] for r in c.execute("PRAGMA table_info(files)")}:
                c.execute("ALTER TABLE files ADD COLUMN odd_case INTEGER NOT NULL DEFAULT 0")

    # -- connections -------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        # Connections are pooled and used by one thread at a time.
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
        conn.execute("PRAGMA foreign_keys = OFF")
        if not self._memory:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.create_function("regexp", 2, _regexp, deterministic=True)
        return conn

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        if self._shared is not None:
            with self._lock:
                yield self._shared
            return
        with self._lock:
            conn = self._idle.pop() if self._idle else None
        conn = conn or self._connect()
        try:
            yield conn
        finally:
            with self._lock:
                keep = not self._closed and len(self._idle) < _MAX_IDLE
                if keep:
                    self._idle.append(conn)
            if not keep:
                conn.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._read() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for conn in [*self._idle, self._shared]:
                if conn is not None:
                    conn.close()
            self._idle.clear()
            self._shared = None

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _bump(c: sqlite3.Connection, workspace: str) -> None:
        c.execute(
            "INSERT INTO workspaces (name, version) VALUES (?, 1) "
            "ON CONFLICT (name) DO UPDATE SET version = version + 1",
            (workspace,),
        )

    @staticmethod
    def _drop_content(c: sqlite3.Connection, file_id: int) -> None:
        c.execute(
            "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE file_id = ?)",
            (file_id,),
        )
        c.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))
        c.execute("DELETE FROM file_text WHERE rowid = ?", (file_id,))

    @staticmethod
    def _where(workspace: str, flt: PathFilter, alias: str = "f") -> tuple[str, list]:
        sql = f"{alias}.workspace = ?"
        args: list = [workspace]
        if flt.prefix != "/":
            sql += f" AND {alias}.path >= ? AND {alias}.path < ?"
            args += [flt.prefix, prefix_upper_bound(flt.prefix)]
        if flt.regex:
            sql += f" AND {alias}.path REGEXP ?"
            args.append(flt.regex)
        return sql, args

    # -- files -------------------------------------------------------------
    def put_file(self, workspace, rec, *, expect_version=None) -> FileRecord | None:
        with self._write() as c:
            row = c.execute(
                f"SELECT id, {_FILE_COLS} FROM files WHERE workspace = ? AND path = ?",
                (workspace, rec.path),
            ).fetchone()
            old = None
            if expect_version is not None and (not row or row[12] != expect_version):
                raise Conflict(f"{rec.path} was changed by someone else; read it again and retry")
            if row:
                old = _record(row[1:])
                rec.version, rec.created_at = old.version + 1, old.created_at
                self._drop_content(c, row[0])
                c.execute(
                    "UPDATE files SET size = ?, sha256 = ?, content_type = ?, blob_key = ?, "
                    "kind = ?, status = ?, error = ?, lines = NULL, chunks = 0, embedder = NULL, "
                    "odd_case = 0, version = ?, updated_at = ?, metadata = ? WHERE id = ?",
                    (rec.size, rec.sha256, rec.content_type, rec.blob_key, rec.kind, rec.status,
                     rec.error, rec.version, rec.updated_at, json.dumps(rec.metadata), row[0]),
                )  # fmt: skip
            else:
                rec.version = 1
                c.execute(
                    f"INSERT INTO files (workspace, {_FILE_COLS}) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, NULL, 1, ?, ?, ?)",
                    (workspace, rec.path, rec.size, rec.sha256, rec.content_type, rec.blob_key,
                     rec.kind, rec.status, rec.error, rec.created_at, rec.updated_at,
                     json.dumps(rec.metadata)),
                )  # fmt: skip
            rec.lines, rec.chunks, rec.embedder = None, 0, None
            self._bump(c, workspace)
            return old

    def set_content(
        self, workspace, path, version, *, text, chunks, vectors, embedder, kind, status,
        error=None,
    ) -> bool:  # fmt: skip
        with self._write() as c:
            row = c.execute(
                "SELECT id FROM files WHERE workspace = ? AND path = ? AND version = ?",
                (workspace, path, version),
            ).fetchone()
            if not row:
                return False
            file_id = row[0]
            self._drop_content(c, file_id)
            lines = None
            if text is not None:
                c.execute("INSERT INTO file_text (rowid, text) VALUES (?, ?)", (file_id, text))
                lines = len(split_lines(text))
            for i, ch in enumerate(chunks):
                blob = None
                if vectors is not None:
                    blob = np.ascontiguousarray(vectors[i], dtype="<f4").tobytes()
                cur = c.execute(
                    "INSERT INTO chunks (file_id, ord, start_line, end_line, vector) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (file_id, ch.ord, ch.start_line, ch.end_line, blob),
                )
                c.execute(
                    "INSERT INTO chunks_fts (rowid, text, heading, path, ws) VALUES (?, ?, ?, ?, ?)",
                    (cur.lastrowid, ch.text, ch.heading, path, workspace),
                )
            c.execute(
                "UPDATE files SET kind = ?, status = ?, error = ?, lines = ?, chunks = ?, "
                "embedder = ?, odd_case = ? WHERE id = ?",
                (kind, status, error, lines, len(chunks),
                 embedder if vectors is not None else None, int(has_odd_case(text)), file_id),
            )  # fmt: skip
            self._bump(c, workspace)
            return True

    def set_vectors(self, workspace, path, version, vectors, embedder) -> bool:
        with self._write() as c:
            row = c.execute(
                "SELECT id FROM files WHERE workspace = ? AND path = ? AND version = ?",
                (workspace, path, version),
            ).fetchone()
            if not row:
                return False
            ids = [r[0] for r in c.execute(
                "SELECT id FROM chunks WHERE file_id = ? ORDER BY ord", (row[0],)
            )]  # fmt: skip
            if len(ids) != len(vectors):
                return False
            c.executemany(
                "UPDATE chunks SET vector = ? WHERE id = ?",
                [(np.ascontiguousarray(v, dtype="<f4").tobytes(), i)
                 for v, i in zip(vectors, ids, strict=True)],
            )  # fmt: skip
            c.execute("UPDATE files SET embedder = ? WHERE id = ?", (embedder, row[0]))
            self._bump(c, workspace)
            return True

    def get_file(self, workspace, path) -> FileRecord | None:
        with self._read() as c:
            row = c.execute(
                f"SELECT {_FILE_COLS} FROM files WHERE workspace = ? AND path = ?",
                (workspace, path),
            ).fetchone()
        return _record(row) if row else None

    def get_text(self, workspace, path) -> str | None:
        with self._read() as c:
            row = c.execute(
                "SELECT t.text FROM files f JOIN file_text t ON t.rowid = f.id "
                "WHERE f.workspace = ? AND f.path = ?",
                (workspace, path),
            ).fetchone()
        return row[0] if row else None

    def get_chunks(self, workspace, path) -> list[Chunk]:
        with self._read() as c:
            rows = c.execute(
                "SELECT c.ord, c.start_line, c.end_line, x.text, x.heading FROM files f "
                "JOIN chunks c ON c.file_id = f.id JOIN chunks_fts x ON x.rowid = c.id "
                "WHERE f.workspace = ? AND f.path = ? ORDER BY c.ord",
                (workspace, path),
            ).fetchall()
        return [Chunk(*r) for r in rows]

    def list_files(self, workspace, flt, *, limit=1000, offset=0, order="path"):
        where, args = self._where(workspace, flt)
        order_sql = "f.updated_at DESC, f.path" if order == "updated" else "f.path"
        with self._read() as c:
            rows = c.execute(
                f"SELECT {_FILE_COLS} FROM files f WHERE {where} "
                f"ORDER BY {order_sql} LIMIT ? OFFSET ?",
                (*args, limit, offset),
            ).fetchall()
        return [_record(r) for r in rows]

    def list_dir(self, workspace, prefix) -> list[DirEntry]:
        n = len(prefix) + 1
        with self._read() as c:
            rows = c.execute(
                """
                SELECT name, COUNT(*), SUM(size), MAX(updated_at), MAX(kind), MAX(lines),
                       MAX(status)
                FROM (SELECT CASE WHEN instr(substr(path, :n), '/') > 0
                                  THEN substr(path, :n, instr(substr(path, :n), '/'))
                                  ELSE substr(path, :n) END AS name,
                             size, updated_at, kind, lines, status
                      FROM files WHERE workspace = :ws AND path >= :lo AND path < :hi)
                GROUP BY name ORDER BY name
                """,
                {"n": n, "ws": workspace, "lo": prefix, "hi": prefix_upper_bound(prefix)},
            ).fetchall()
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
        with self._write() as c:
            row = c.execute(
                f"SELECT id, {_FILE_COLS} FROM files WHERE workspace = ? AND path = ?",
                (workspace, path),
            ).fetchone()
            if not row:
                return None
            self._drop_content(c, row[0])
            c.execute("DELETE FROM files WHERE id = ?", (row[0],))
            self._bump(c, workspace)
            return _record(row[1:])

    def move_file(self, workspace, src, dst) -> FileRecord:
        with self._write() as c:
            row = c.execute(
                "SELECT id FROM files WHERE workspace = ? AND path = ?", (workspace, src)
            ).fetchone()
            if not row:
                raise NotFound(f"no such file: {src}")
            if c.execute(
                "SELECT 1 FROM files WHERE workspace = ? AND path = ?", (workspace, dst)
            ).fetchone():
                raise Conflict(f"destination already exists: {dst}")
            c.execute("UPDATE files SET path = ? WHERE id = ?", (dst, row[0]))
            c.execute(
                "UPDATE chunks_fts SET path = ? WHERE rowid IN "
                "(SELECT id FROM chunks WHERE file_id = ?)",
                (dst, row[0]),
            )
            self._bump(c, workspace)
            out = c.execute(f"SELECT {_FILE_COLS} FROM files WHERE id = ?", (row[0],)).fetchone()
            return _record(out)

    def move_dir(self, workspace, src, dst) -> int:
        with self._write() as c:
            try:
                moved = c.execute(
                    "UPDATE files SET path = ? || substr(path, ?) "
                    "WHERE workspace = ? AND path >= ? AND path < ?",
                    (dst, len(src) + 1, workspace, src + "/", prefix_upper_bound(src + "/")),
                ).rowcount
            except sqlite3.IntegrityError:
                raise Conflict(f"a file already exists under {dst}") from None
            if moved:
                c.execute(
                    "UPDATE chunks_fts SET path = (SELECT f.path FROM chunks c "
                    "JOIN files f ON f.id = c.file_id WHERE c.id = chunks_fts.rowid) "
                    "WHERE rowid IN (SELECT c.id FROM chunks c JOIN files f ON f.id = c.file_id "
                    "WHERE f.workspace = ? AND f.path >= ? AND f.path < ?)",
                    (workspace, dst + "/", prefix_upper_bound(dst + "/")),
                )
                self._bump(c, workspace)
            return moved

    # -- retrieval ---------------------------------------------------------
    @staticmethod
    def _match_expr(workspace: str, query: str) -> str | None:
        words, phrases = query_terms(query)
        # Prefix-match non-ASCII words: unicode61 cannot stem or segment them.
        terms = [f'"{w}"' if w.isascii() else f'"{w}"*' for w in words]
        terms += [f'"{p}"' for p in phrases]
        if not terms:
            return None
        ws = workspace.replace('"', "")
        return f'ws:"{ws}" AND {{text heading path}}:({" OR ".join(terms)})'

    def search_keyword(self, workspace, query, flt, limit) -> list[ChunkHit]:
        match = self._match_expr(workspace, query)
        if match is None:
            return []
        where, args = self._where(workspace, flt)
        sql = (
            f"SELECT c.id, f.path, c.start_line, c.end_line, chunks_fts.text, "
            f"chunks_fts.heading, -{_BM25} AS score "
            "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
            "JOIN files f ON f.id = c.file_id "
            f"WHERE chunks_fts MATCH ? AND {where} ORDER BY score DESC, c.id LIMIT ?"
        )
        with self._read() as c:
            rows = c.execute(sql, (match, *args, limit)).fetchall()
        return [ChunkHit(*r) for r in rows]

    def _matrix(self, c: sqlite3.Connection, workspace: str, embedder: str):
        """All vectors of a workspace as one matrix, cached until the next write."""
        row = c.execute("SELECT version FROM workspaces WHERE name = ?", (workspace,)).fetchone()
        version = row[0] if row else 0
        key = (workspace, embedder)
        with self._lock:
            cached = self._vcache.get(key)
        if cached and cached[0] == version:
            return cached[1:]
        rows = c.execute(
            "SELECT c.id, c.file_id, c.vector FROM chunks c JOIN files f ON f.id = c.file_id "
            "WHERE f.workspace = ? AND f.embedder = ? AND c.vector IS NOT NULL",
            (workspace, embedder),
        ).fetchall()
        dim = len(rows[0][2]) // 4 if rows else 0
        rows = [r for r in rows if len(r[2]) == dim * 4]
        ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
        fids = np.fromiter((r[1] for r in rows), dtype=np.int64, count=len(rows))
        mat = np.frombuffer(b"".join(r[2] for r in rows), dtype="<f4").reshape(len(rows), dim)
        with self._lock:
            self._vcache[key] = (version, ids, fids, mat)
        return ids, fids, mat

    def search_vector(self, workspace, vector, embedder, flt, limit) -> list[ChunkHit]:
        with self._read() as c:
            ids, fids, mat = self._matrix(c, workspace, embedder)
            if not len(ids) or mat.shape[1] != len(vector):
                return []
            scores = mat @ np.asarray(vector, dtype="<f4")
            if flt.prefix != "/" or flt.regex:
                where, args = self._where(workspace, flt)
                allowed = [r[0] for r in c.execute(f"SELECT f.id FROM files f WHERE {where}", args)]
                scores = np.where(np.isin(fids, allowed), scores, -np.inf)
            k = min(limit, int(np.isfinite(scores).sum()))
            if k <= 0:
                return []
            top = np.argpartition(-scores, k - 1)[:k]
            top = top[np.argsort(-scores[top], kind="stable")]
            by_id = {}
            marks = ",".join("?" * len(top))
            # The owner is re-checked here (not in SQL, which would turn the id
            # lookup into a scan of the workspace's files).
            for *row, owner in c.execute(
                "SELECT c.id, f.path, c.start_line, c.end_line, x.text, x.heading, f.workspace "
                "FROM chunks c JOIN files f ON f.id = c.file_id "
                f"JOIN chunks_fts x ON x.rowid = c.id WHERE c.id IN ({marks})",
                [int(ids[i]) for i in top],
            ):
                if owner == workspace:
                    by_id[row[0]] = row
        return [
            ChunkHit(*by_id[int(ids[i])], float(scores[i])) for i in top if int(ids[i]) in by_id
        ]

    def iter_text(self, workspace, flt, literals=None, *, odd_case=False):
        where, args = self._where(workspace, flt)
        likes = []
        for lit in literals or []:
            # `%` and `_` are LIKE wildcards; search for the plain runs between them.
            likes += [p for p in _LIKE_WILDCARDS.split(lit) if len(p) >= 3]
        with self._read() as c:
            if likes:
                candidates = c.execute(
                    f"SELECT f.id, f.path FROM files f JOIN file_text t ON t.rowid = f.id "
                    f"WHERE {where}{' AND t.text LIKE ?' * len(likes)}",
                    [*args, *(f"%{p}%" for p in likes)],
                ).fetchall()
                if odd_case:
                    candidates += c.execute(
                        f"SELECT f.id, f.path FROM files f WHERE {where} AND f.odd_case = 1", args
                    ).fetchall()
                candidates = sorted(set(candidates), key=lambda r: r[1])
            else:
                candidates = c.execute(
                    f"SELECT f.id, f.path FROM files f WHERE {where} AND f.lines IS NOT NULL "
                    "ORDER BY f.path",
                    args,
                ).fetchall()
        for file_id, path in candidates:
            with self._read() as c:
                # Re-check the owner: the file may be gone or renamed by now.
                row = c.execute(
                    "SELECT t.text FROM files f JOIN file_text t ON t.rowid = f.id "
                    "WHERE f.id = ? AND f.workspace = ? AND f.path = ?",
                    (file_id, workspace, path),
                ).fetchone()
            if row:
                yield path, row[0]

    # -- maintenance -------------------------------------------------------
    def files_to_embed(self, embedder, limit=100) -> list[tuple[str, str]]:
        with self._read() as c:
            return c.execute(
                "SELECT workspace, path FROM files WHERE status = ? AND chunks > 0 "
                "AND (embedder IS NULL OR embedder != ?) LIMIT ?",
                (READY, embedder, limit),
            ).fetchall()

    def pending_files(self, limit=1000) -> list[tuple[str, str]]:
        with self._read() as c:
            return c.execute(
                "SELECT workspace, path FROM files WHERE status = 'pending' LIMIT ?", (limit,)
            ).fetchall()

    def stats(self, workspace) -> dict:
        with self._read() as c:
            files, size, chunks, pending, failed = c.execute(
                "SELECT COUNT(*), COALESCE(SUM(size), 0), COALESCE(SUM(chunks), 0), "
                "COALESCE(SUM(status = 'pending'), 0), COALESCE(SUM(status = 'failed'), 0) "
                "FROM files WHERE workspace = ?",
                (workspace,),
            ).fetchone()
            embedded = c.execute(
                "SELECT COUNT(*) FROM chunks c JOIN files f ON f.id = c.file_id "
                "WHERE f.workspace = ? AND c.vector IS NOT NULL",
                (workspace,),
            ).fetchone()[0]
        return {"files": files, "bytes": size, "chunks": chunks, "embedded_chunks": embedded,
                "pending": pending, "failed": failed}  # fmt: skip

    def workspaces(self) -> list[str]:
        with self._read() as c:
            return [r[0] for r in c.execute("SELECT DISTINCT workspace FROM files ORDER BY 1")]

    # -- API keys ----------------------------------------------------------
    def create_key(self, key: ApiKey, token_hash: str) -> None:
        with self._write() as c:
            c.execute(
                "INSERT INTO api_keys (id, name, token_hash, workspace, read_only, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (key.id, key.name, token_hash, key.workspace, int(key.read_only), key.created_at),
            )

    def find_key(self, token_hash: str) -> ApiKey | None:
        with self._read() as c:
            r = c.execute(
                "SELECT id, name, workspace, read_only, created_at, last_used_at FROM api_keys "
                "WHERE token_hash = ?",
                (token_hash,),
            ).fetchone()
        return ApiKey(r[0], r[1], r[2], bool(r[3]), r[4], r[5]) if r else None

    def list_keys(self) -> list[ApiKey]:
        with self._read() as c:
            rows = c.execute(
                "SELECT id, name, workspace, read_only, created_at, last_used_at FROM api_keys "
                "ORDER BY created_at"
            ).fetchall()
        return [ApiKey(r[0], r[1], r[2], bool(r[3]), r[4], r[5]) for r in rows]

    def delete_key(self, key_id: str) -> bool:
        with self._write() as c:
            return c.execute("DELETE FROM api_keys WHERE id = ?", (key_id,)).rowcount > 0
