"""Configuration: defaults that need nothing, overridable by `AGENTDOCS_*` env vars."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_EMBEDDINGS = "model2vec:minishlab/potion-retrieval-32M"


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(f"AGENTDOCS_{name}")
    return value if value not in (None, "") else default


def _flag(name: str) -> bool:
    return (_env(name, "") or "").lower() in ("1", "true", "yes", "on")


def _list(name: str) -> list[str] | None:
    return [v.strip() for v in (_env(name, "") or "").split(",") if v.strip()] or None


@dataclass
class Settings:
    #: Where the embedded index and local blobs live.
    data_dir: Path = field(default_factory=lambda: Path("~/.agentdocs").expanduser())
    #: `sqlite:///path` (default: `<data_dir>/index.db`) or `postgresql://...`.
    database_url: str | None = None
    #: A directory or `file://` URL (default: `<data_dir>/blobs`) or `s3://bucket/prefix`.
    storage_url: str | None = None
    #: `provider[:model]`, see `agentdocs.embeddings`.
    embeddings: str = DEFAULT_EMBEDDINGS
    #: Root API key. Unset (and no keys created) means open access: local use only.
    api_key: str | None = None
    #: Disable every write, whatever the key.
    read_only: bool = False
    max_file_mb: int = 100
    #: Target chunk size in characters.
    chunk_size: int = 1200
    #: Semantic hits below this cosine similarity are never returned (0 disables).
    min_similarity: float = 0.15
    #: Background indexing threads.
    workers: int = 2
    #: Extra `Host` header values the MCP endpoint accepts (it always accepts localhost).
    allowed_hosts: list[str] = field(default_factory=list)
    #: Browser origins allowed to call the API cross-site (the bundled UI needs none).
    cors_origins: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir).expanduser()
        if not self.database_url:
            self.database_url = f"sqlite:///{self.data_dir / 'index.db'}"
        if not self.storage_url:
            self.storage_url = str(self.data_dir / "blobs")

    @classmethod
    def from_env(cls, **overrides) -> Settings:
        """Read `AGENTDOCS_*` variables; explicit non-None `overrides` win."""
        values: dict = {
            "data_dir": _env("DATA_DIR"),
            "database_url": _env("DATABASE_URL"),
            "storage_url": _env("STORAGE_URL"),
            "embeddings": _env("EMBEDDINGS"),
            "api_key": _env("API_KEY"),
            "read_only": _flag("READ_ONLY") or None,
            "max_file_mb": int(_env("MAX_FILE_MB", "0") or 0) or None,
            "chunk_size": int(_env("CHUNK_SIZE", "0") or 0) or None,
            "workers": int(_env("WORKERS", "0") or 0) or None,
            "min_similarity": float(_env("MIN_SIMILARITY")) if _env("MIN_SIMILARITY") else None,
            "allowed_hosts": _list("ALLOWED_HOSTS"),
            "cors_origins": _list("CORS_ORIGINS"),
        }
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**{k: v for k, v in values.items() if v is not None})
