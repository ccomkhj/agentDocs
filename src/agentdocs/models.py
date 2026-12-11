"""Plain data types shared by every layer."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

# File lifecycle: `pending` (stored, not yet indexed) -> `ready` | `failed`.
PENDING, READY, FAILED = "pending", "ready", "failed"


def now() -> float:
    return time.time()


def split_lines(text: str) -> list[str]:
    """Lines of `text` as an editor counts them (a final newline adds no line)."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


@dataclass
class FileRecord:
    """One stored file. `path` is absolute POSIX style inside a workspace."""

    path: str
    size: int
    sha256: str
    content_type: str
    blob_key: str
    kind: str = "binary"  # parser kind: text | pdf | docx | ... | binary
    status: str = PENDING
    error: str | None = None
    lines: int | None = None  # line count of the extracted text, None if there is none
    chunks: int = 0
    embedder: str | None = None  # id of the embedder that produced the stored vectors
    version: int = 1
    created_at: float = field(default_factory=now)
    updated_at: float = field(default_factory=now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        """JSON-safe view without storage internals."""
        d = asdict(self)
        d.pop("blob_key")
        d.pop("embedder")
        if not d["error"]:
            d.pop("error")
        if not d["metadata"]:
            d.pop("metadata")
        return d


@dataclass
class Chunk:
    """A line-addressable slice of a file's text; the unit of retrieval."""

    ord: int
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    text: str
    heading: str = ""  # trail of enclosing markdown headings, for context


@dataclass
class ChunkHit:
    """A chunk returned by one retriever, best first."""

    chunk_id: int
    path: str
    start_line: int
    end_line: int
    text: str
    heading: str
    score: float


@dataclass
class SearchHit:
    """A fused search result."""

    path: str
    start_line: int
    end_line: int
    text: str
    heading: str
    score: float
    keyword_rank: int | None = None
    semantic_rank: int | None = None

    def public(self) -> dict[str, Any]:
        d = {
            "path": self.path,
            "lines": [self.start_line, self.end_line],
            "score": round(self.score, 5),
            "text": self.text,
        }
        if self.heading:
            d["heading"] = self.heading
        matched = []
        if self.keyword_rank is not None:
            matched.append("keyword")
        if self.semantic_rank is not None:
            matched.append("semantic")
        d["matched"] = matched
        return d


@dataclass
class DirEntry:
    """One row of an `ls`: a file or an (implicit) directory."""

    name: str
    path: str
    is_dir: bool
    size: int = 0  # for directories: total bytes underneath
    files: int = 1  # for directories: number of files underneath
    updated_at: float = 0.0
    kind: str | None = None
    lines: int | None = None
    status: str | None = None

    def public(self) -> dict[str, Any]:
        if self.is_dir:
            return {
                "name": self.name,
                "path": self.path,
                "type": "dir",
                "files": self.files,
                "size": self.size,
                "updated_at": self.updated_at,
            }
        d = {
            "name": self.name,
            "path": self.path,
            "type": "file",
            "size": self.size,
            "updated_at": self.updated_at,
            "kind": self.kind,
            "lines": self.lines,
        }
        if self.status and self.status != READY:
            d["status"] = self.status
        return d


@dataclass
class GrepMatch:
    path: str
    line: int
    text: str
    before: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)


@dataclass
class ApiKey:
    id: str
    name: str
    workspace: str
    read_only: bool
    created_at: float
    last_used_at: float | None = None

    def public(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PathFilter:
    """Restricts an operation to part of the tree.

    `prefix` is a literal path prefix (served by a b-tree range scan), `regex` an
    optional anchored pattern derived from a glob. Both must match.
    """

    prefix: str = "/"
    regex: str | None = None
