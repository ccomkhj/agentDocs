"""Index backends. `open_index` picks one from a URL."""

from __future__ import annotations

from pathlib import Path

from .base import Index

__all__ = ["Index", "open_index"]


def open_index(url: str) -> Index:
    """Open an index from a URL.

    - `sqlite:///path/to/index.db` or a bare filesystem path -> SQLite
    - `postgresql://user:pass@host/db` -> PostgreSQL (+ pgvector, pg_trgm)
    """
    if url.startswith(("postgresql://", "postgres://")):
        from .postgres import PostgresIndex

        return PostgresIndex(url)
    from .sqlite import SqliteIndex

    path = url
    for scheme in ("sqlite:///", "sqlite://", "sqlite:"):
        if url.startswith(scheme):
            path = url[len(scheme) :]
            break
    if path != ":memory:":
        Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        path = str(Path(path).expanduser())
    return SqliteIndex(path)
