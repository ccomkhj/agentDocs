"""Command line interface: `agentdocs serve`, `agentdocs mcp`, `agentdocs add ...`.

File commands work on the local data directory by default, or on a remote
server when `--url` / `AGENTDOCS_URL` is given.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import click

from . import __version__
from .config import Settings
from .errors import AgentDocsError

SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", ".tox",
             ".mypy_cache", ".pytest_cache", ".ruff_cache", ".idea", ".vscode", "dist", "build"}  # fmt: skip
SKIP_FILES = {".DS_Store", "Thumbs.db"}


class _Context:
    """Lazily opens whatever the command needs: a local engine or a remote client."""

    def __init__(self, data_dir, url, api_key, workspace, embeddings):
        try:
            # --api-key is the key to send with --url and, for `serve`, the key to require.
            self.settings = Settings.from_env(
                data_dir=data_dir, embeddings=embeddings, api_key=api_key
            )
        except ValueError as e:
            raise click.UsageError(str(e)) from None
        self.url = url
        self.api_key = self.settings.api_key
        self.workspace = workspace
        self._engine = None

    @property
    def engine(self):
        if self._engine is None:
            from .service import Engine

            try:
                self._engine = Engine(self.settings)
            except ValueError as e:  # e.g. an unknown embeddings provider
                raise click.UsageError(str(e)) from None
        return self._engine

    def client(self):
        from .client import Client, LocalClient

        if self.url:
            return Client(self.url, self.api_key, workspace=self.workspace)
        return LocalClient(self.engine.drive(self.workspace or "default"))

    def close(self):
        if self._engine is not None:
            self._engine.close()


class _Group(click.Group):
    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except AgentDocsError as e:
            raise click.ClickException(str(e)) from None
        finally:
            if isinstance(ctx.obj, _Context):
                ctx.obj.close()


@click.group(cls=_Group, context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="agentdocs")
@click.option(
    "--data-dir",
    envvar="AGENTDOCS_DATA_DIR",
    type=click.Path(file_okay=False),
    help="Local data directory [default: ~/.agentdocs].",
)
@click.option(
    "--url",
    envvar="AGENTDOCS_URL",
    help="Talk to a remote agentDocs server instead of the local data directory.",
)
@click.option(
    "--api-key",
    envvar="AGENTDOCS_API_KEY",
    help="API key to send with --url, or for `serve` the root key to require.",
)
@click.option(
    "--workspace", "-w", envvar="AGENTDOCS_WORKSPACE", help="Workspace [default: default]."
)
@click.option(
    "--embeddings",
    envvar="AGENTDOCS_EMBEDDINGS",
    help="Embedding provider[:model], e.g. model2vec, openai:text-embedding-3-small, none.",
)
@click.option("-v", "--verbose", is_flag=True, help="Debug logging.")
@click.pass_context
def main(ctx, data_dir, url, api_key, workspace, embeddings, verbose):  # fmt: skip
    """agentDocs: a cloud drive for AI agents, with hybrid search over MCP."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    if not verbose:
        for noisy in ("httpx", "botocore", "google"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
    ctx.obj = _Context(data_dir, url, api_key, workspace, embeddings)


# ---------------------------------------------------------------- servers
@main.command()
@click.option(
    "--host",
    default="127.0.0.1",
    envvar="AGENTDOCS_HOST",
    show_default=True,
    help="Interface to bind. Use 0.0.0.0 to accept remote connections.",
)
@click.option("--port", default=8321, envvar="AGENTDOCS_PORT", show_default=True, type=int)
@click.pass_obj
def serve(obj: _Context, host, port):  # fmt: skip
    """Run the server: web UI at /, REST API at /v1, MCP at /mcp."""
    import uvicorn

    from .api import create_app

    settings = obj.settings
    try:
        app = create_app(settings)
    except ValueError as e:
        raise click.UsageError(str(e)) from None
    local = host in ("127.0.0.1", "localhost", "::1")
    shown = "localhost" if local or host == "0.0.0.0" else host
    base = f"http://{shown}:{port}"
    lines = [
        f"agentDocs {__version__}",
        f"  Web UI     {base}/",
        f"  MCP        {base}/mcp",
        f"  REST API   {base}/v1",
        f"  Data       {settings.database_url}",
        f"  Blobs      {settings.storage_url}",
        f"  Embeddings {settings.embeddings}",
    ]
    if app.state.auth.open:
        lines.append(
            "  Auth       open (this machine only). Set AGENTDOCS_API_KEY to serve remotely."
        )
    else:
        lines.append("  Auth       API key required")
    click.echo("\n".join(lines), err=True)
    uvicorn.run(app, host=host, port=port, log_level="warning", proxy_headers=True)


@main.command()
@click.option(
    "--read-only",
    is_flag=True,
    envvar="AGENTDOCS_READ_ONLY",
    help="Expose only the search and read tools.",
)
@click.pass_obj
def mcp(obj: _Context, read_only):  # fmt: skip
    """Run an MCP server over stdio (for Claude Desktop, Cursor, and friends).

    Serves the local data directory, or proxies nothing: for a remote server
    point your MCP client at its /mcp URL directly.
    """
    from .mcp_server import build_mcp

    engine = obj.engine
    engine.resume()
    drive = engine.drive(obj.workspace or "default", read_only=read_only)
    build_mcp(lambda headers: drive, read_only=drive.read_only).run("stdio")


# ---------------------------------------------------------------- files
def _walk(root: Path):
    if root.is_file():
        yield root, root.name
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            if name in SKIP_FILES or name.startswith("."):
                continue
            path = Path(dirpath) / name
            yield path, path.relative_to(root).as_posix()


@main.command()
@click.argument("sources", nargs=-1, required=True, type=click.Path(exists=True))
@click.option(
    "--to", "dest", default="/", show_default=True, help="Destination directory in the drive."
)
@click.option("--force", is_flag=True, help="Re-upload files even if unchanged.")
@click.pass_obj
def add(obj: _Context, sources, dest, force):  # fmt: skip
    """Upload files or directories (recursively). Unchanged files are skipped.

    \b
      agentdocs add ./handbook                 # -> /handbook/...
      agentdocs add report.pdf --to /reports   # -> /reports/report.pdf
    """
    client = obj.client()
    limit = obj.settings.max_file_mb * 1024 * 1024
    added = skipped = failed = 0
    for source in sources:
        root = Path(source).resolve()
        base = dest.rstrip("/") + "/" + (root.name + "/" if root.is_dir() else "")
        for path, rel in _walk(root):
            target = base + rel
            try:
                if path.stat().st_size > limit:
                    raise AgentDocsError(f"larger than {obj.settings.max_file_mb} MB")
                data = path.read_bytes()
                if not force:
                    try:
                        if client.stat(target)["sha256"] == hashlib.sha256(data).hexdigest():
                            skipped += 1
                            continue
                    except AgentDocsError:
                        pass
                info = client.put(target, data)
                added += 1
                note = "" if info.get("lines") is not None else "  (no text extracted)"
                click.echo(f"  + {target}{note}")
            except (OSError, AgentDocsError) as e:
                failed += 1
                click.echo(f"  ! {target}: {e}", err=True)
    click.echo(f"{added} added, {skipped} unchanged" + (f", {failed} failed" if failed else ""))
    if failed:
        sys.exit(1)


@main.command()
@click.argument("source")
@click.option(
    "--to", "dest", default="/", show_default=True, help="Destination directory in the drive."
)
@click.option("--delete", is_flag=True, help="Remove mirrored files that are gone at the source.")
@click.option("--overwrite", is_flag=True, help="Replace existing files this sync did not create.")
@click.option("--dry-run", is_flag=True, help="Show what would change without changing anything.")
@click.option("--every", type=float, metavar="MINUTES", help="Keep running, syncing this often.")
@click.pass_obj
def sync(obj: _Context, source, dest, delete, overwrite, dry_run, every):  # fmt: skip
    """Mirror an S3 prefix or a Google Drive folder into the drive.

    \b
      agentdocs sync s3://bucket/reports --to /reports
      agentdocs sync gdrive://<folder-id> --to /team-drive --delete
      agentdocs sync https://drive.google.com/drive/folders/<id> --every 15

    Unchanged files are not downloaded again. Runs next to the data (the same
    AGENTDOCS_* settings as the server), not through --url.
    """
    from .sync import open_source
    from .sync import sync as run_sync

    if obj.url:
        raise click.UsageError(
            "sync writes to the drive's own storage: run it with the server's "
            "AGENTDOCS_* settings (for Docker: `docker compose exec agentdocs agentdocs sync ...`)"
        )
    marks = {"added": "+", "updated": "~", "deleted": "-", "skipped": "?", "failed": "!"}

    def show(kind: str, path: str, detail: str) -> None:
        click.echo(f"  {marks[kind]} {path}" + (f": {detail}" if detail else ""),
                   err=kind == "failed")  # fmt: skip

    drive = obj.engine.drive(obj.workspace or "default")
    src = open_source(source)
    while True:
        try:
            report = run_sync(drive, src, dest, delete=delete, overwrite=overwrite,
                              dry_run=dry_run, on_event=show)  # fmt: skip
        except AgentDocsError as e:
            if not every:
                raise
            click.echo(f"sync failed: {e}", err=True)
        else:
            click.echo(("would be: " if dry_run else "") + report.summary())
            if not every and report.failed:
                sys.exit(1)
        if not every:
            return
        time.sleep(every * 60)


@main.command()
@click.argument("query")
@click.option("--path", "-p", help="Directory or file to search within.")
@click.option("--glob", "-g", help="Only files matching this glob.")
@click.option(
    "--mode",
    "-m",
    type=click.Choice(["hybrid", "keyword", "semantic"]),
    default="hybrid",
    show_default=True,
)
@click.option("--limit", "-n", default=5, show_default=True)
@click.option("--json", "as_json", is_flag=True, help="Print raw JSON.")
@click.pass_obj
def search(obj: _Context, query, path, glob, mode, limit, as_json):  # fmt: skip
    """Hybrid search (keywords + meaning) across all files."""
    res = obj.client().search(query, path=path, glob=glob, mode=mode, limit=limit)
    if as_json:
        return click.echo(json.dumps(res, indent=2, ensure_ascii=False))
    if res.get("note"):
        click.echo(f"note: {res['note']}", err=True)
    if not res["results"]:
        return click.echo("no results")
    for i, hit in enumerate(res["results"], start=1):
        start, end = hit["lines"]
        where = f"{hit['path']}:{start}-{end}" if end else hit["path"]
        click.secho(f"[{i}] {where}", fg="cyan", bold=True, nl=False)
        click.echo(f"  {hit['score']:.2f} ({'+'.join(hit['matched'])})")
        text = hit["text"].strip()
        click.echo(
            "    " + "\n    ".join(text[:400].split("\n")) + ("…" if len(text) > 400 else "")
        )
        click.echo()


@main.command()
@click.argument("pattern")
@click.argument("path", required=False)
@click.option("--glob", "-g", help="Only files matching this glob.")
@click.option("--ignore-case", "-i", is_flag=True)
@click.option("--context", "-C", default=0, help="Lines of context around matches.")
@click.option("--files", "-l", "files_only", is_flag=True, help="Only print matching file paths.")
@click.option("--limit", "-n", default=200, show_default=True)
@click.pass_obj
def grep(obj: _Context, pattern, path, glob, ignore_case, context, files_only, limit):  # fmt: skip
    """Regex search over the text of every file (PDFs and Office files included)."""
    res = obj.client().grep(pattern, path=path, glob=glob, ignore_case=ignore_case,
                            context=context, limit=limit, files_only=files_only)  # fmt: skip
    if files_only:
        for p in res["counts"]:
            click.echo(p)
    for m in res["matches"]:
        first = m["line"] - len(m.get("before", []))
        for i, text in enumerate(m.get("before", [])):
            click.echo(f"{m['path']}-{first + i}-{text}")
        click.echo(click.style(m["path"], fg="magenta") + ":"
                   + click.style(str(m["line"]), fg="green") + ":" + m["text"])  # fmt: skip
        for i, text in enumerate(m.get("after", []), start=1):
            click.echo(f"{m['path']}-{m['line'] + i}-{text}")
    if res["truncated"]:
        click.echo("(results truncated)", err=True)
    if not res["counts"]:
        sys.exit(1)


@main.command()
@click.argument("path", default="/")
@click.pass_obj
def ls(obj: _Context, path):
    """List a directory."""
    for e in obj.client().ls(path)["entries"]:
        if e["type"] == "dir":
            click.echo(click.style(e["name"] + "/", fg="blue", bold=True) + f"  {e['files']} files")
        else:
            lines = f", {e['lines']} lines" if e.get("lines") is not None else ""
            click.echo(f"{e['name']}  ({e['kind']}, {e['size']} bytes{lines})")


@main.command()
@click.argument("path")
@click.option("--offset", default=1, help="First line to print.")
@click.option("--limit", type=int, help="Number of lines.")
@click.option("--raw", is_flag=True, help="Write the original bytes to stdout instead of text.")
@click.pass_obj
def cat(obj: _Context, path, offset, limit, raw):
    """Print a file as text (or the original bytes with --raw)."""
    client = obj.client()
    if raw:
        return sys.stdout.buffer.write(client.download(path))
    res = client.read(path, offset, limit)
    click.echo("\n".join(res["lines"]))
    if res["truncated"]:
        click.echo(f"(truncated at line {res['start'] + len(res['lines']) - 1} "
                   f"of {res['total_lines']})", err=True)  # fmt: skip


@main.command()
@click.argument("path")
@click.option("--recursive", "-r", is_flag=True, help="Delete a directory and its contents.")
@click.pass_obj
def rm(obj: _Context, path, recursive):
    """Delete a file or directory."""
    n = obj.client().delete(path, recursive=recursive)["deleted"]
    click.echo(f"deleted {n} file{'s' if n != 1 else ''}")


@main.command()
@click.argument("source")
@click.argument("destination")
@click.pass_obj
def mv(obj: _Context, source, destination):
    """Move or rename a file or directory."""
    n = obj.client().move(source, destination)["moved"]
    click.echo(f"moved {n} file{'s' if n != 1 else ''}")


@main.command()
@click.pass_obj
def info(obj: _Context):
    """Show drive statistics and configuration."""
    click.echo(json.dumps(obj.client().info(), indent=2))


@main.command()
@click.pass_obj
def reindex(obj: _Context):
    """Re-parse, re-chunk and re-embed every file from the stored originals.

    Run this after changing AGENTDOCS_EMBEDDINGS or upgrading parsers.
    """
    n = obj.engine.reindex(obj.workspace)
    click.echo(f"reindexed {n} files")


# ---------------------------------------------------------------- keys
@main.group()
def keys():
    """Manage API keys (each key is bound to one workspace)."""


def _auth(obj: _Context):
    from .auth import Authenticator

    return Authenticator(obj.engine.index, obj.settings.api_key)


@keys.command("create")
@click.argument("name")
@click.option("--workspace", "-w", help="Workspace the key can access [default: default].")
@click.option("--read-only", is_flag=True, help="The key can search and read but not write.")
@click.pass_obj
def keys_create(obj: _Context, name, workspace, read_only):
    """Create an API key bound to one workspace."""
    workspace = workspace or obj.workspace or "default"
    obj.engine.drive(workspace)  # validates the name
    key, token = _auth(obj).create_key(name, workspace, read_only=read_only)
    click.echo(f"id:        {key.id}\nworkspace: {key.workspace}\nread-only: {key.read_only}")
    click.echo(f"token:     {token}")
    click.echo("Store the token now; it cannot be shown again.", err=True)


@keys.command("list")
@click.pass_obj
def keys_list(obj: _Context):
    """List keys (tokens are never shown)."""
    for k in _auth(obj).index.list_keys():
        mode = "read-only" if k.read_only else "read-write"
        click.echo(f"{k.id}  {k.name}  workspace={k.workspace}  {mode}")


@keys.command("revoke")
@click.argument("key_id")
@click.pass_obj
def keys_revoke(obj: _Context, key_id):
    """Revoke a key by id."""
    if not _auth(obj).index.delete_key(key_id):
        raise click.ClickException(f"no such key: {key_id}")
    click.echo("revoked")


if __name__ == "__main__":
    main()
