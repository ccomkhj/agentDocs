"""Mirror an external source into a drive and keep it fresh.

    agentdocs sync s3://bucket/reports --to /reports
    agentdocs sync gdrive://<folder-id> --to /team-drive --delete

A `Source` lists remote files with a fingerprint (`etag`) that changes when
the content does. `sync` uploads what is new or changed, skips the rest, and
with `delete=True` removes files whose remote original is gone. What a sync
created is remembered in each file's metadata, so a sync never touches files
that came from somewhere else.

Adding a source is one class: implement `Source.iter_files` and register a
URL scheme in `open_source`.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from .. import paths
from ..errors import AgentDocsError, InvalidRequest, NotFound
from ..models import PathFilter
from ..service import Drive

__all__ = ["RemoteFile", "Source", "SyncReport", "open_source", "sync"]

SOURCE_KEY = "sync_source"  # metadata: id of the source a file was mirrored from
ETAG_KEY = "sync_etag"  # metadata: the remote fingerprint it was mirrored at


@dataclass
class RemoteFile:
    """One file at the source. `path` is relative to the source's root."""

    path: str
    etag: str  # changes whenever the content changes
    fetch: Callable[[], bytes]
    size: int | None = None  # None when the source cannot tell without downloading
    content_type: str | None = None
    skip: str | None = None  # why this entry cannot be mirrored (then `fetch` is unused)


class Source(ABC):
    """Something files can be mirrored from."""

    #: Stable identifier, stored with every mirrored file (e.g. `s3://bucket/prefix`).
    id: str

    @abstractmethod
    def iter_files(self) -> Iterator[RemoteFile]:
        """Every file under the source's root. Raise `SourceError` if it cannot be listed."""


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: int = 0
    deleted: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)  # path -> reason
    failed: dict[str, str] = field(default_factory=dict)  # path -> error

    def summary(self) -> str:
        parts = [f"{len(self.added)} added", f"{len(self.updated)} updated",
                 f"{self.unchanged} unchanged"]  # fmt: skip
        for label, items in (("deleted", self.deleted), ("skipped", self.skipped),
                             ("failed", self.failed)):  # fmt: skip
            if items:
                parts.append(f"{len(items)} {label}")
        return ", ".join(parts)


_GDRIVE_URL = re.compile(r"https://drive\.google\.com/drive/(?:u/\d+/)?folders/([\w-]+)")


def open_source(url: str) -> Source:
    """Build a source from a URL: `s3://bucket/prefix`, `gdrive://<folder-id>`."""
    url = (url or "").strip()
    if url.startswith("s3://"):
        from .s3 import S3Source

        bucket, _, prefix = url[len("s3://") :].partition("/")
        if not bucket:
            raise InvalidRequest("an S3 source looks like s3://bucket/optional/prefix")
        return S3Source(bucket, prefix)
    m = _GDRIVE_URL.match(url) or re.fullmatch(r"gdrive:(?://)?([\w-]+)", url)
    if m:
        from .gdrive import GoogleDriveSource

        return GoogleDriveSource(m.group(1))
    raise InvalidRequest(
        f"unknown source {url!r}: use s3://bucket/prefix, gdrive://<folder-id> or a "
        "Google Drive folder link (local folders are uploaded with `agentdocs add`)"
    )


def sync(
    drive: Drive,
    source: Source | str,
    dest: str = "/",
    *,
    delete: bool = False,
    overwrite: bool = False,
    dry_run: bool = False,
    on_event: Callable[[str, str, str], None] | None = None,
) -> SyncReport:
    """Mirror `source` into the directory `dest` of `drive`.

    - Files whose remote fingerprint is unchanged are not downloaded again.
    - A file that already exists at a target path but was not put there by a
      sync of this source is left alone (reported as failed) unless `overwrite`.
    - `delete` removes files this source created earlier that are gone remotely.
      Nothing is deleted when the source lists no files at all, which is far
      more likely a wrong URL or a permissions problem than an emptied folder.
    - `dry_run` reports what would happen without downloading or changing anything.

    `on_event(kind, path, detail)` is called as things happen; `kind` is one of
    added, updated, deleted, skipped, failed.
    """
    if isinstance(source, str):
        source = open_source(source)
    base = paths.normalize_dir(dest)
    limit = drive.engine.settings.max_file_mb * 1024 * 1024
    report = SyncReport()
    seen: set[str] = set()
    listed = 0

    def emit(kind: str, path: str, detail: str = "") -> None:
        if on_event:
            on_event(kind, path, detail)

    for item in source.iter_files():
        listed += 1
        try:
            target = paths.normalize(base + item.path)
        except AgentDocsError as e:
            report.failed[item.path] = str(e)
            emit("failed", item.path, str(e))
            continue
        seen.add(target)
        if item.skip:
            report.skipped[target] = item.skip
            emit("skipped", target, item.skip)
            continue
        try:
            try:
                current = drive.stat(target)
            except NotFound:
                current = None
            mine = current is not None and current.metadata.get(SOURCE_KEY) == source.id
            if mine and current.metadata.get(ETAG_KEY) == item.etag:
                report.unchanged += 1
                continue
            if current is not None and not mine and not overwrite:
                raise AgentDocsError("already exists and was not created by this sync")
            if item.size is not None and item.size > limit:
                reason = f"larger than {drive.engine.settings.max_file_mb} MB"
                report.skipped[target] = reason
                emit("skipped", target, reason)
                continue
            if not dry_run:
                drive.put(
                    target,
                    item.fetch(),
                    content_type=item.content_type,
                    metadata={SOURCE_KEY: source.id, ETAG_KEY: item.etag},
                )
            kind = "updated" if current is not None else "added"
            getattr(report, kind).append(target)
            emit(kind, target)
        except Exception as e:  # one bad file must not stop the mirror
            report.failed[target] = str(e) or type(e).__name__
            emit("failed", target, report.failed[target])

    if delete and listed:
        for path in _mirrored(drive, base, source.id):
            if path not in seen:
                if not dry_run:
                    drive.delete(path)
                report.deleted.append(path)
                emit("deleted", path)
    return report


def _mirrored(drive: Drive, base: str, source_id: str) -> list[str]:
    """Paths under `base` that an earlier sync of this source created."""
    out: list[str] = []
    offset = 0
    while True:
        page = drive._index.list_files(
            drive.workspace, PathFilter(prefix=base), limit=1000, offset=offset
        )
        out += [f.path for f in page if f.metadata.get(SOURCE_KEY) == source_id]
        offset += len(page)
        if len(page) < 1000:
            return out
