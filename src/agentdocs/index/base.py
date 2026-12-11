"""The Index contract: metadata, extracted text and search structures.

Everything that must scale with the corpus sits behind this interface, so the
same service runs on embedded SQLite (one process, zero setup) or PostgreSQL
(many stateless replicas). Blob bytes live in a `BlobStore`, never here.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator

import numpy as np

from ..models import ApiKey, Chunk, ChunkHit, DirEntry, FileRecord, PathFilter

_WORD = re.compile(r"\w+", re.UNICODE)
_PHRASE = re.compile(r'"([^"]+)"')
MAX_QUERY_TERMS = 32
STOPWORDS = frozenset(
    "a an and are as at be but by can do does did for from had has have how i if in into is it "
    "its me my no not of on or our should so than that the their them then there these they "
    "this to was we were what when where which who whom why will with would you your".split()
)


# Non-ASCII letters that a case-insensitive regex equates with the ASCII
# letters s, k and i. The grep prefilter folds ASCII case only, so files
# containing them are flagged (`odd_case`) and always scanned for such patterns.
_ODD_CASE = ("\u017f", "\u212a", "\u0130", "\u0131")


def has_odd_case(text: str | None) -> bool:
    return bool(text) and any(ch in text for ch in _ODD_CASE)


def query_terms(query: str) -> tuple[list[str], list[str]]:
    """Split a free-text query into (words, quoted phrases), lowercased.

    English stopwords are removed from the words (never from phrases).
    """
    phrases = [" ".join(_WORD.findall(p.lower())) for p in _PHRASE.findall(query)]
    words = _WORD.findall(_PHRASE.sub(" ", query).lower())
    seen: set[str] = set()
    uniq = [w for w in words if not (w in seen or seen.add(w))]
    # Terms are OR-ed, so function words would match nearly every passage and
    # add noise to the ranking. Drop them unless the query is nothing else.
    content = [w for w in uniq if w not in STOPWORDS]
    phrases = [p for p in phrases if p][:8]
    return (content if content or phrases else uniq)[:MAX_QUERY_TERMS], phrases


class Index(ABC):
    """Storage-engine interface. All methods are thread-safe and synchronous."""

    #: Human readable backend name, e.g. "sqlite".
    name: str = "index"

    # -- lifecycle ---------------------------------------------------------
    @abstractmethod
    def close(self) -> None: ...

    # -- files -------------------------------------------------------------
    @abstractmethod
    def put_file(
        self, workspace: str, rec: FileRecord, *, expect_version: int | None = None
    ) -> FileRecord | None:
        """Insert or replace the file at `rec.path`; drop any previous content.

        Sets `rec.version` (and keeps `created_at` on replace). Returns the
        record that was replaced, so the caller can release its blob. With
        `expect_version`, raises Conflict unless the file is at that version.
        """

    @abstractmethod
    def set_content(
        self,
        workspace: str,
        path: str,
        version: int,
        *,
        text: str | None,
        chunks: list[Chunk],
        vectors: np.ndarray | None,
        embedder: str | None,
        kind: str,
        status: str,
        error: str | None = None,
    ) -> bool:
        """Attach extracted text + chunks (+ unit-length vectors) to a file.

        Applied only if the file is still at `version`; returns whether it was.
        """

    @abstractmethod
    def set_vectors(
        self, workspace: str, path: str, version: int, vectors: np.ndarray, embedder: str
    ) -> bool:
        """Replace just the vectors of a file's chunks (re-embedding)."""

    @abstractmethod
    def get_file(self, workspace: str, path: str) -> FileRecord | None: ...

    @abstractmethod
    def get_text(self, workspace: str, path: str) -> str | None: ...

    @abstractmethod
    def get_chunks(self, workspace: str, path: str) -> list[Chunk]: ...

    @abstractmethod
    def list_files(
        self,
        workspace: str,
        flt: PathFilter,
        *,
        limit: int = 1000,
        offset: int = 0,
        order: str = "path",
    ) -> list[FileRecord]:
        """Files matching `flt`, ordered by `path` or by `updated` (newest first)."""

    @abstractmethod
    def list_dir(self, workspace: str, prefix: str) -> list[DirEntry]:
        """Immediate children of directory `prefix` (which ends with `/`)."""

    @abstractmethod
    def delete_file(self, workspace: str, path: str) -> FileRecord | None: ...

    @abstractmethod
    def move_file(self, workspace: str, src: str, dst: str) -> FileRecord:
        """Rename a file. Raises NotFound / Conflict (destination exists)."""

    @abstractmethod
    def move_dir(self, workspace: str, src: str, dst: str) -> int:
        """Rename every file under `src/` to the same place under `dst/`, atomically.

        Returns the number of files moved. Raises Conflict, moving nothing, if
        any destination path is taken.
        """

    # -- retrieval ---------------------------------------------------------
    @abstractmethod
    def search_keyword(
        self, workspace: str, query: str, flt: PathFilter, limit: int
    ) -> list[ChunkHit]:
        """BM25-style lexical ranking of chunks."""

    @abstractmethod
    def search_vector(
        self, workspace: str, vector: np.ndarray, embedder: str, flt: PathFilter, limit: int
    ) -> list[ChunkHit]:
        """Cosine ranking of chunks embedded by `embedder`."""

    @abstractmethod
    def iter_text(
        self,
        workspace: str,
        flt: PathFilter,
        literals: list[str] | None = None,
        *,
        odd_case: bool = False,
    ) -> Iterator[tuple[str, str]]:
        """Yield `(path, text)` in path order for files that may match a grep.

        `literals` are substrings a match must contain; the backend uses a
        trigram index to skip files lacking them (ASCII-case-insensitively,
        false positives allowed, false negatives not). With `odd_case`, files
        flagged by `has_odd_case` are yielded whatever they contain.
        """

    # -- maintenance -------------------------------------------------------
    @abstractmethod
    def files_to_embed(self, embedder: str, limit: int = 100) -> list[tuple[str, str]]:
        """`(workspace, path)` of ready files whose vectors are missing or stale."""

    @abstractmethod
    def pending_files(self, limit: int = 1000) -> list[tuple[str, str]]: ...

    @abstractmethod
    def stats(self, workspace: str) -> dict: ...

    @abstractmethod
    def workspaces(self) -> list[str]: ...

    # -- API keys ----------------------------------------------------------
    @abstractmethod
    def create_key(self, key: ApiKey, token_hash: str) -> None: ...

    @abstractmethod
    def find_key(self, token_hash: str) -> ApiKey | None: ...

    @abstractmethod
    def list_keys(self) -> list[ApiKey]: ...

    @abstractmethod
    def delete_key(self, key_id: str) -> bool: ...
