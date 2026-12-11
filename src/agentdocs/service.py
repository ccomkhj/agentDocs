"""The engine and the per-workspace `Drive` API.

`Engine` owns the pluggable parts (index, blob store, embedder) and the
ingestion pipeline: store blob -> extract text -> chunk -> embed -> index.
`Drive` is what agents, the REST API, the CLI and library users all call:
a small filesystem-shaped surface (`ls`, `glob`, `read`, `grep`, `search`,
`write`, `edit`, `move`, `delete`) scoped to one workspace.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import re
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import regex

from . import paths
from .chunking import chunk_text
from .config import Settings
from .embeddings import Embedder, make_embedder
from .errors import Conflict, InvalidRequest, NotFound, PermissionDenied, TooLarge
from .index import Index, open_index
from .models import (
    FAILED,
    PENDING,
    READY,
    Chunk,
    ChunkHit,
    DirEntry,
    FileRecord,
    GrepMatch,
    PathFilter,
    SearchHit,
    now,
    split_lines,
)
from .parsers import guess_content_type, parse
from .regex_literals import required_literals
from .storage import BlobStore, open_blob_store

log = logging.getLogger(__name__)

DEFAULT_WORKSPACE = "default"
_WORKSPACE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_RRF_K = 60
_MARKDOWN_EXTENSIONS = {"md", "markdown", "mdx", "qmd", "rmd", "txt", "text"}
# Content types that say nothing about the file (what curl and browsers send by default).
_GENERIC_TYPES = {"", "application/octet-stream", "application/x-www-form-urlencoded",
                  "multipart/form-data", "binary/octet-stream"}  # fmt: skip
_SEMANTIC_FLOOR = 0.5  # keep semantic hits scoring at least this fraction of the best
# Grep runs the pattern on a whole file first and line by line only if that
# matches. That shortcut is wrong for patterns that can tell where a line sits
# in the file or cannot backtrack out of a neighbouring line: text anchors,
# groups other than `(?:`, possessive quantifiers, fuzzy matching.
_UNSAFE_PRECHECK = re.compile(r"\\[AZzG]|\(\?(?!:)|[*+?}]\+|\{(?!\d+(?:,\d*)?\}|,\d+\})|\[:")
_RECURSION = re.compile(
    r"\(\?(?:R|[+-]?\d+|&\w+|P>\w+)\)"
)  # (?R), (?1), (?&name): unbounded memory
_REPEAT = re.compile(r"\{(\d*)(?:,(\d*))?\}")
MAX_PATTERN_CHARS = 2000
MAX_REPEAT = 100_000  # counted repeats are expanded when a regex is compiled
EMBED_RETRY_AFTER = 30.0  # seconds to serve keyword-only after the embedder failed
MAX_LINE_CHARS = 2000  # lines longer than this are clipped in `read` output
READ_DEFAULT_LINES = 2000
READ_MAX_CHARS = 200_000
GREP_LINE_CHARS = 500


@dataclass
class ReadResult:
    file: FileRecord
    start: int  # line number of the first returned line (1-based)
    lines: list[str]
    total_lines: int
    truncated: bool  # more lines exist after the returned window


@dataclass
class GrepResult:
    matches: list[GrepMatch] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)  # path -> matching lines
    truncated: bool = False  # stopped at `limit` or the time budget
    files_scanned: int = 0
    indexed: bool = False  # whether the trigram index narrowed the scan


@dataclass
class SearchResult:
    hits: list[SearchHit]
    mode: str  # the mode actually used
    note: str | None = None  # e.g. why semantic search was skipped


class Engine:
    """Process-wide resources. Create one, hand out `Drive`s per workspace."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        index: Index | None = None,
        blobs: BlobStore | None = None,
        embedder: Embedder | None | str = "from-settings",
    ):
        self.settings = settings or Settings.from_env()
        self.index = index or open_index(self.settings.database_url)
        self.blobs = blobs or open_blob_store(self.settings.storage_url)
        if embedder == "from-settings":
            embedder = make_embedder(self.settings.embeddings)
        self.embedder: Embedder | None = embedder  # type: ignore[assignment]
        self._embed_error: str | None = None  # last failure, surfaced in search notes
        self._embed_down_until = 0.0  # monotonic time before which the embedder is not called
        self._embed_backlog = False  # files were indexed without vectors meanwhile
        self._pool = ThreadPoolExecutor(
            max_workers=max(1, self.settings.workers), thread_name_prefix="agentdocs-index"
        )
        self._closed = False

    # -- public ------------------------------------------------------------
    def drive(self, workspace: str = DEFAULT_WORKSPACE, *, read_only: bool = False) -> Drive:
        if not isinstance(workspace, str) or not _WORKSPACE.fullmatch(workspace):
            raise InvalidRequest(
                "workspace names are 1-64 chars of a-z, 0-9, '-' and '_' (starting alphanumeric)"
            )
        return Drive(self, workspace, read_only=read_only or self.settings.read_only)

    def resume(self) -> None:
        """Pick up work a previous process left behind (call once at startup)."""
        self._pool.submit(self._drain_pending)
        if self.embedder is not None:
            self._pool.submit(self._warm_up)

    def _drain_pending(self) -> None:
        """Index files that were uploaded but never processed (e.g. the process died)."""
        seen: set[tuple[str, str]] = set()
        while not self._closed:
            todo = [t for t in self.index.pending_files() if tuple(t) not in seen]
            if not todo:
                return
            for workspace, path in todo:
                if self._closed:
                    return
                seen.add((workspace, path))
                self._process_stored(workspace, path)

    def _warm_up(self) -> None:
        """Load the embedding model now, not on the first request, then catch up."""
        try:
            self.embedder.embed_query("warm up")
            log.info("embedding model ready: %s", self.embedder.id)
        except Exception as e:
            self._embedder_failed(e)
            log.warning(
                "embedding model %s is unavailable (%s); serving keyword search only",
                self.embedder.id, self._embed_error,
            )  # fmt: skip
            return
        self.reembed()

    def _embedder_failed(self, e: Exception) -> None:
        """Stop calling the embedder for a while: an outage must not slow every request."""
        self._embed_error = str(e) or type(e).__name__
        self._embed_down_until = time.monotonic() + EMBED_RETRY_AFTER
        self._embed_backlog = True

    def _embedder_ok(self) -> None:
        self._embed_error = None
        if self._embed_backlog and not self._closed:
            self._embed_backlog = False
            with contextlib.suppress(RuntimeError):  # shutting down
                self._pool.submit(self.reembed)  # catch up on what the outage skipped

    def reembed(self, batch: int = 50) -> int:
        """Embed files whose vectors are missing or from another model. Returns files done."""
        if self.embedder is None:
            return 0
        done = 0
        seen: set[tuple[str, str]] = set()
        while not self._closed:
            todo = [t for t in self.index.files_to_embed(self.embedder.id, batch) if t not in seen]
            if not todo:
                break
            for workspace, path in todo:
                seen.add((workspace, path))
                rec = self.index.get_file(workspace, path)
                chunks = self.index.get_chunks(workspace, path)
                if rec is None or not chunks:
                    continue
                vectors = self._embed(path, chunks)
                if vectors is None:
                    return done  # embedder is down; try again on next start
                if self.index.set_vectors(workspace, path, rec.version, vectors, self.embedder.id):
                    done += 1
        if done:
            log.info("re-embedded %d files with %s", done, self.embedder.id)
        return done

    def reindex(self, workspace: str | None = None) -> int:
        """Re-run the full pipeline (parse, chunk, embed) from the stored blobs."""
        count = 0
        for ws in [workspace] if workspace else self.index.workspaces():
            offset = 0
            while True:
                page = self.index.list_files(ws, PathFilter(), limit=500, offset=offset)
                for rec in page:
                    self._process_stored(ws, rec.path)
                    count += 1
                offset += len(page)
                if len(page) < 500:
                    break
        return count

    def close(self) -> None:
        self._closed = True
        self._pool.shutdown(wait=True, cancel_futures=True)
        self.index.close()
        self.blobs.close()

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- pipeline ----------------------------------------------------------
    def _embed(self, path: str, chunks: list[Chunk]):
        """Vectors for chunks, or None when semantic indexing is unavailable."""
        if self.embedder is None or not chunks:
            return None
        if time.monotonic() < self._embed_down_until:
            self._embed_backlog = True
            return None
        name = paths.basename(path)
        # Give each chunk its context: where it lives and under which headings.
        inputs = [f"{name}\n{c.heading}\n{c.text}".strip() for c in chunks]
        try:
            vectors = self.embedder.embed_documents(inputs)
        except Exception as e:
            if self._embed_error is None:
                log.warning(
                    "embedding with %s failed (%s); indexing keyword-only for now. "
                    "Files are embedded automatically once the model is available.",
                    self.embedder.id, e,
                )  # fmt: skip
            self._embedder_failed(e)
            return None
        self._embedder_ok()
        return vectors

    def _process(self, workspace: str, rec: FileRecord, data: bytes) -> None:
        """Extract, chunk, embed and index one stored file."""
        try:
            parsed = parse(paths.basename(rec.path), data, rec.content_type)
            # Converted documents come out as Markdown; in code and config
            # files a leading `#` is a comment, not a heading.
            ext = rec.path.rsplit("/", 1)[-1].rpartition(".")[2].lower()
            chunks = chunk_text(
                parsed.text or "",
                target=self.settings.chunk_size,
                hard_max=self.settings.chunk_size * 2,
                headings=parsed.kind != "text" or ext in _MARKDOWN_EXTENSIONS,
            )
            if not chunks:
                # No text (image, archive, scan...): still findable by its name.
                chunks = [Chunk(0, 0, 0, "", "")]
            vectors = self._embed(rec.path, chunks)
            self.index.set_content(
                workspace, rec.path, rec.version,
                text=parsed.text, chunks=chunks, vectors=vectors,
                embedder=self.embedder.id if self.embedder else None,
                kind=parsed.kind, status=READY,
            )  # fmt: skip
        except Exception as e:
            log.exception("indexing %s:%s failed", workspace, rec.path)
            self.index.set_content(
                workspace, rec.path, rec.version, text=None, chunks=[Chunk(0, 0, 0, "", "")],
                vectors=None, embedder=None, kind=rec.kind, status=FAILED,
                error=f"{type(e).__name__}: {e}"[:500],
            )  # fmt: skip

    def _process_stored(self, workspace: str, path: str) -> None:
        rec = self.index.get_file(workspace, path)
        if rec is None:
            return
        try:
            data = self.blobs.get(rec.blob_key)
        except KeyError:
            log.error("blob missing for %s:%s", workspace, path)
            self.index.set_content(
                workspace, path, rec.version, text=None, chunks=[Chunk(0, 0, 0, "", "")],
                vectors=None, embedder=None, kind=rec.kind, status=FAILED,
                error="the stored file is missing; upload it again",
            )  # fmt: skip
            return
        self._process(workspace, rec, data)

    def embed_query(self, query: str):
        """The query's vector. Fails fast for a while after the embedder failed."""
        if time.monotonic() < self._embed_down_until:
            raise RuntimeError(self._embed_error or "embedding model unavailable")
        try:
            vector = self.embedder.embed_query(query)
        except Exception as e:
            self._embedder_failed(e)
            raise
        self._embedder_ok()
        return vector


class Drive:
    """A workspace: an isolated file tree with search. Cheap to create."""

    def __init__(self, engine: Engine, workspace: str, *, read_only: bool = False):
        self.engine = engine
        self.workspace = workspace
        self.read_only = read_only
        self._index = engine.index
        self._blobs = engine.blobs

    # -- writes ------------------------------------------------------------
    def _check_writable(self) -> None:
        if self.read_only:
            raise PermissionDenied("this drive is read-only")

    def put(
        self,
        path: str,
        data: bytes,
        *,
        content_type: str | None = None,
        metadata: dict | None = None,
        wait: bool = True,
        expect_version: int | None = None,
    ) -> FileRecord:
        """Store a file (any format) and index it. Overwrites an existing path.

        With `wait=False` indexing happens in the background and the returned
        record has status `pending`. With `expect_version` the write is refused
        (Conflict) unless the file is currently at that version.
        """
        self._check_writable()
        path = paths.normalize(path)
        limit = self.engine.settings.max_file_mb * 1024 * 1024
        if len(data) > limit:
            raise TooLarge(f"file exceeds the {self.engine.settings.max_file_mb} MB limit")
        content_type = (content_type or "").strip()
        if content_type.split(";")[0].lower() in _GENERIC_TYPES:
            content_type = guess_content_type(path)
        rec = FileRecord(
            path=path,
            size=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            content_type=content_type,
            blob_key=f"{self.workspace}/{uuid.uuid4().hex[:2]}/{uuid.uuid4().hex}",
            status=PENDING,
            metadata=metadata or {},
            updated_at=now(),
        )
        self._check_free(path)
        self._blobs.put(rec.blob_key, data)
        try:
            old = self._index.put_file(self.workspace, rec, expect_version=expect_version)
        except BaseException:
            self._blobs.delete(rec.blob_key)
            raise
        if old is not None:
            self._blobs.delete(old.blob_key)
        if wait:
            self.engine._process(self.workspace, rec, data)
            return self._index.get_file(self.workspace, path) or rec
        # The worker reads the blob back, so queued uploads do not pile up in memory.
        self.engine._pool.submit(self.engine._process_stored, self.workspace, path)
        return rec

    def write(self, path: str, text: str, **kwargs) -> FileRecord:
        """Store a UTF-8 text file."""
        return self.put(path, text.encode("utf-8"), **kwargs)

    def edit(self, path: str, old: str, new: str, *, replace_all: bool = False) -> FileRecord:
        """Replace an exact string in a text file (`old` must be unique unless `replace_all`)."""
        self._check_writable()
        rec = self.stat(path)
        if rec.kind != "text":
            raise InvalidRequest(
                f"{rec.path} is a {rec.kind} file; only plain-text files can be edited in place"
            )
        if old == new:
            raise InvalidRequest("old and new strings are identical")
        text = self._index.get_text(self.workspace, rec.path) or ""
        count = text.count(old) if old else 0
        if count == 0:
            raise InvalidRequest("old string not found in file (it must match exactly)")
        if count > 1 and not replace_all:
            raise InvalidRequest(
                f"old string occurs {count} times; add context to make it unique or set replace_all"
            )
        return self.put(
            rec.path, text.replace(old, new).encode("utf-8"),
            content_type=rec.content_type, metadata=rec.metadata, expect_version=rec.version,
        )  # fmt: skip

    def delete(self, path: str, *, recursive: bool = False) -> int:
        """Delete a file, or with `recursive` everything under a directory. Returns the count."""
        self._check_writable()
        path = paths.normalize(path)
        rec = self._index.delete_file(self.workspace, path)
        if rec is not None:
            self._blobs.delete(rec.blob_key)
            return 1
        flt = PathFilter(prefix=path + "/")
        if not self._index.list_files(self.workspace, flt, limit=1):
            raise NotFound(f"no such file or directory: {path}")
        if not recursive:
            raise InvalidRequest(f"{path} is a directory; pass recursive=true to delete it")
        count = 0
        while page := self._index.list_files(self.workspace, flt, limit=500):
            for item in page:
                gone = self._index.delete_file(self.workspace, item.path)
                if gone is not None:
                    self._blobs.delete(gone.blob_key)
                    count += 1
        return count

    def move(self, src: str, dst: str) -> int:
        """Rename a file or a whole directory. Returns the number of files moved."""
        self._check_writable()
        src, dst = paths.normalize(src), paths.normalize(dst)
        if src == dst:
            raise InvalidRequest("source and destination are the same")
        if dst.startswith(src + "/"):
            raise InvalidRequest(f"cannot move {src} into itself")
        if self._index.get_file(self.workspace, src) is not None:
            self._check_free(dst)
            self._index.move_file(self.workspace, src, dst)
            return 1
        if not self._index.list_files(self.workspace, PathFilter(prefix=src + "/"), limit=1):
            raise NotFound(f"no such file or directory: {src}")
        if self._index.get_file(self.workspace, dst) is not None:
            raise Conflict(f"destination already exists: {dst}")
        self._check_free(dst)
        return self._index.move_dir(self.workspace, src, dst)

    # -- reads -------------------------------------------------------------
    def stat(self, path: str) -> FileRecord:
        path = paths.normalize(path)
        rec = self._index.get_file(self.workspace, path)
        if rec is None:
            raise NotFound(f"no such file: {path}{self._suggest(path)}")
        return rec

    def exists(self, path: str) -> bool:
        return self._index.get_file(self.workspace, paths.normalize(path)) is not None

    def download(self, path: str) -> tuple[FileRecord, Iterator[bytes]]:
        """The original bytes, exactly as uploaded."""
        rec = self.stat(path)
        try:
            return rec, self._blobs.stream(rec.blob_key)
        except KeyError:  # replaced or deleted between the two calls
            raise NotFound(f"no such file: {rec.path}") from None

    def read_bytes(self, path: str) -> bytes:
        return self._blobs.get(self.stat(path).blob_key)

    def read(self, path: str, offset: int = 1, limit: int | None = None) -> ReadResult:
        """Lines `offset .. offset+limit-1` of a file's text (PDF, DOCX... are converted)."""
        rec = self.stat(path)
        if rec.status == PENDING:
            raise Conflict(f"{rec.path} is still being indexed; try again in a moment")
        text = self._index.get_text(self.workspace, rec.path)
        if text is None:
            why = f" ({rec.error})" if rec.error else ""
            raise InvalidRequest(
                f"{rec.path} has no text content: it is a {rec.kind} file{why}. "
                "Download the original instead."
            )
        lines = split_lines(text)
        offset = max(1, int(offset or 1))
        limit = READ_DEFAULT_LINES if limit is None else max(1, int(limit))
        window, chars = [], 0
        for line in lines[offset - 1 : offset - 1 + limit]:
            if len(line) > MAX_LINE_CHARS:
                line = line[:MAX_LINE_CHARS] + f" …[+{len(line) - MAX_LINE_CHARS} chars]"
            chars += len(line) + 1
            if chars > READ_MAX_CHARS and window:
                break
            window.append(line)
        return ReadResult(rec, offset, window, len(lines), offset - 1 + len(window) < len(lines))

    def ls(self, path: str = "/") -> list[DirEntry]:
        """Immediate children of a directory, directories first."""
        prefix = paths.normalize_dir(path)
        entries = self._index.list_dir(self.workspace, prefix)
        if not entries and prefix != "/":
            rec = self._index.get_file(self.workspace, prefix[:-1])
            if rec is None:
                raise NotFound(f"no such file or directory: {prefix[:-1]}")
            return [DirEntry(paths.basename(rec.path), rec.path, False, rec.size, 1,
                             rec.updated_at, rec.kind, rec.lines, rec.status)]  # fmt: skip
        return sorted(entries, key=lambda e: (not e.is_dir, e.name.casefold(), e.name))

    def glob(
        self, pattern: str, path: str = "/", *, limit: int = 1000, order: str = "updated"
    ) -> list[FileRecord]:
        """Files matching a glob (`**/*.pdf`), most recently modified first."""
        return self._index.list_files(
            self.workspace, paths.path_filter(path, pattern), limit=limit, order=order
        )

    def stats(self) -> dict:
        s = self._index.stats(self.workspace)
        embedder = self.engine.embedder
        s.update(
            workspace=self.workspace,
            index=self._index.name,
            storage=self._blobs.name,
            embeddings=embedder.id if embedder else None,
        )
        return s

    # -- search ------------------------------------------------------------
    def _scope(self, path: str | None, glob: str | None) -> PathFilter:
        """A filter for `path`, which may be a directory, a single file, or a glob."""
        if path is not None and not isinstance(path, str):
            raise InvalidRequest("path must be a string")
        if glob is not None and not isinstance(glob, str):
            raise InvalidRequest("glob must be a string")
        path = (path or "/").strip()
        if path in ("", "/", "."):
            return paths.path_filter("/", glob)
        exact = paths.normalize(path)
        if self._index.get_file(self.workspace, exact) is not None:
            return PathFilter(prefix=exact, regex="^" + re.escape(exact) + "$")
        # Names may contain `[` or `?` (`/app/[id]/page.tsx`), so a path is a glob
        # only when nothing is stored under it literally.
        is_dir = self._index.list_files(self.workspace, PathFilter(prefix=exact + "/"), limit=1)
        if glob is None and paths.GLOB_CHARS.search(path) and not is_dir:
            return paths.path_filter("/", path)
        return paths.path_filter(path, glob)

    def search(
        self,
        query: str,
        *,
        path: str | None = None,
        glob: str | None = None,
        mode: str = "hybrid",
        limit: int = 10,
        max_per_file: int = 3,
    ) -> SearchResult:
        """Ranked passages for a natural-language or keyword query.

        `hybrid` fuses BM25 and vector rankings with reciprocal rank fusion;
        `keyword` and `semantic` run one retriever only.
        """
        if mode not in ("hybrid", "keyword", "semantic"):
            raise InvalidRequest("mode must be hybrid, keyword or semantic")
        if not query or not query.strip():
            raise InvalidRequest("query must not be empty")
        limit = max(1, min(int(limit), 100))
        flt = self._scope(path, glob)
        depth = max(limit * 4, 40)
        engine, note = self.engine, None

        keyword: list[ChunkHit] = []
        if mode != "semantic":
            keyword = self._index.search_keyword(self.workspace, query, flt, depth)

        semantic: list[ChunkHit] = []
        if mode != "keyword":
            if engine.embedder is None:
                note = "semantic search is disabled (AGENTDOCS_EMBEDDINGS=none)"
            else:
                try:
                    vector = engine.embed_query(query)
                    semantic = self._index.search_vector(
                        self.workspace, vector, engine.embedder.id, flt, depth
                    )
                    # Vector search always returns its k nearest, however far.
                    # Drop the clearly unrelated tail relative to the best hit.
                    if semantic:
                        floor = max(
                            semantic[0].score * _SEMANTIC_FLOOR, engine.settings.min_similarity
                        )
                        semantic = [h for h in semantic if h.score >= floor and h.score > 0]
                except Exception as e:
                    note = f"semantic search unavailable: {str(e) or type(e).__name__}"
            if note:
                if mode == "semantic":
                    return SearchResult([], "semantic", note)
                mode, note = "keyword", note + "; showing keyword results"

        fused: dict[int, SearchHit] = {}
        retrievers = (("keyword_rank", keyword), ("semantic_rank", semantic))
        # Scores are relative to the best possible outcome: rank 1 in every
        # retriever that ran. In hybrid mode a passage found by only one of
        # the two therefore tops out at 0.5.
        ran = 2 if mode == "hybrid" else 1
        for attr, hits in retrievers:
            for rank, h in enumerate(hits, start=1):
                hit = fused.get(h.chunk_id)
                if hit is None:
                    hit = fused[h.chunk_id] = SearchHit(
                        h.path, h.start_line, h.end_line, h.text, h.heading, 0.0
                    )
                setattr(hit, attr, rank)
                # Reciprocal rank fusion.
                hit.score += (_RRF_K + 1) / (_RRF_K + rank) / ran
        # On a tie, exact-term evidence wins over similarity alone.
        ranked = sorted(
            fused.values(),
            key=lambda h: (-round(h.score, 6), h.keyword_rank is None, h.path, h.start_line),
        )
        out: list[SearchHit] = []
        per_file: dict[str, int] = {}
        for hit in ranked:
            if per_file.get(hit.path, 0) >= max_per_file:
                continue
            per_file[hit.path] = per_file.get(hit.path, 0) + 1
            out.append(hit)
            if len(out) >= limit:
                break
        return SearchResult(out, mode, note)

    def grep(
        self,
        pattern: str,
        *,
        path: str | None = None,
        glob: str | None = None,
        ignore_case: bool = False,
        context: int = 0,
        limit: int = 100,
        files_only: bool = False,
        timeout: float = 15.0,
    ) -> GrepResult:
        """Regex search, line by line, over the text of every file in scope.

        A trigram index skips files that cannot match, so this stays fast on
        large drives. `limit` caps matching lines (or files with `files_only`).
        """
        if not pattern or not isinstance(pattern, str):
            raise InvalidRequest("pattern must be a non-empty string")
        if len(pattern) > MAX_PATTERN_CHARS:
            raise InvalidRequest(f"pattern longer than {MAX_PATTERN_CHARS} characters")
        if _RECURSION.search(pattern):
            raise InvalidRequest("recursive patterns are not supported")
        # `a{5000000}` costs gigabytes to compile; nested repeats multiply.
        expansion = 1
        for lo, hi in _REPEAT.findall(pattern):
            expansion *= max(int(lo or 0), 1)
            if expansion > MAX_REPEAT or int(hi or 0) > MAX_REPEAT:
                raise InvalidRequest(f"repeat counts above {MAX_REPEAT} are not supported")
        flags = regex.MULTILINE | (regex.IGNORECASE if ignore_case else 0)
        try:
            rx = regex.compile(pattern, flags)
        except regex.error as e:
            raise InvalidRequest(f"invalid regex: {e}") from e
        except (RecursionError, MemoryError, OverflowError):
            raise InvalidRequest("regex is too complex") from None
        literals = required_literals(pattern, ignore_case)
        # A case-insensitive `s`, `k` or `i` also matches a few non-ASCII letters
        # the index does not fold; files containing those are scanned regardless.
        odd_case = bool(rx.flags & regex.IGNORECASE) and any(
            c in "skiSKI" for lit in literals for c in lit
        )
        precheck = not _UNSAFE_PRECHECK.search(pattern)
        context = max(0, min(int(context), 20))
        limit = max(1, min(int(limit), 5000))
        result = GrepResult(indexed=bool(literals))
        deadline = time.monotonic() + timeout

        def remaining() -> float:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError
            return left

        try:
            for file_path, text in self._index.iter_text(
                self.workspace, self._scope(path, glob), literals, odd_case=odd_case
            ):
                result.files_scanned += 1
                if precheck and not rx.search(text, timeout=remaining()):
                    continue
                lines = split_lines(text)
                found = 0
                for i, line in enumerate(lines):
                    m = rx.search(line, timeout=remaining())
                    if not m:
                        continue
                    found += 1
                    if files_only:
                        break
                    if len(result.matches) < limit:
                        result.matches.append(
                            GrepMatch(
                                file_path, i + 1, _clip(line, m.start()),
                                [_clip(s) for s in lines[max(0, i - context) : i]],
                                [_clip(s) for s in lines[i + 1 : i + 1 + context]],
                            )
                        )  # fmt: skip
                    else:
                        result.truncated = True
                        break
                if found:
                    result.counts[file_path] = found
                if result.truncated or (files_only and len(result.counts) >= limit):
                    result.truncated = True
                    break
        except TimeoutError:
            result.truncated = True
        except (MemoryError, RecursionError):
            raise InvalidRequest("regex is too complex") from None
        return result

    # -- internals ---------------------------------------------------------
    def _check_free(self, path: str) -> None:
        """Refuse a path that would make one name both a file and a directory."""
        parts = path.split("/")
        for i in range(2, len(parts)):
            parent = "/".join(parts[:i])
            if self._index.get_file(self.workspace, parent) is not None:
                raise Conflict(f"{parent} is a file, so nothing can be stored under it")
        if self._index.list_files(self.workspace, PathFilter(prefix=path + "/"), limit=1):
            raise Conflict(f"{path} is a directory")

    def _suggest(self, path: str) -> str:
        """A hint for a mistyped path: files with the same name elsewhere."""
        name = paths.basename(path)
        flt = PathFilter(regex="/" + re.escape(name) + "$")
        hits = self._index.list_files(self.workspace, flt, limit=3)
        if not hits:
            return ""
        return ". Did you mean: " + ", ".join(h.path for h in hits) + "?"


def _clip(line: str, focus: int = 0) -> str:
    """Shorten a very long line, keeping the region around `focus` visible."""
    if len(line) <= GREP_LINE_CHARS:
        return line
    start = max(0, min(focus - GREP_LINE_CHARS // 4, len(line) - GREP_LINE_CHARS))
    return ("…" if start else "") + line[start : start + GREP_LINE_CHARS] + "…"
