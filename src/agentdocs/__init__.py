"""agentDocs: a cloud drive for AI agents with hybrid search over MCP.

Embedded use, no server required::

    import agentdocs

    drive = agentdocs.open("./my-drive")
    drive.write("/notes/retry.md", "# Retries\\nWe back off exponentially...")
    for hit in drive.search("how do we handle failures?").hits:
        print(hit.path, hit.start_line, hit.text[:80])
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["Client", "Drive", "Engine", "LocalClient", "Settings", "__version__", "open"]


def open(data_dir=None, *, workspace: str = "default", **settings):  # noqa: A001
    """Open (or create) a local drive and return it.

    `data_dir` defaults to `$AGENTDOCS_DATA_DIR` or `~/.agentdocs`; extra keyword
    arguments override `Settings` fields (e.g. `embeddings="none"`).
    """
    from .config import Settings
    from .service import Engine

    return Engine(Settings.from_env(data_dir=data_dir, **settings)).drive(workspace)


def __getattr__(name: str):  # lazy imports keep `import agentdocs` fast
    if name in ("Engine", "Drive"):
        from . import service

        return getattr(service, name)
    if name in ("Client", "LocalClient"):
        from . import client

        return getattr(client, name)
    if name == "Settings":
        from .config import Settings

        return Settings
    raise AttributeError(name)
