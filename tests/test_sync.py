from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from agentdocs.cli import main
from agentdocs.errors import InvalidRequest, SourceError
from agentdocs.sync import RemoteFile, Source, open_source, sync
from agentdocs.sync.gdrive import API, FOLDER, GoogleDriveSource
from agentdocs.sync.s3 import S3Source


class FakeSource(Source):
    """An in-memory source: `files` maps a relative path to its content."""

    id = "fake://one"

    def __init__(self, files: dict[str, bytes]):
        self.files = files
        self.fetched: list[str] = []

    def iter_files(self):
        for path, data in sorted(self.files.items()):
            yield RemoteFile(
                path, etag=str(hash(data)), size=len(data),
                fetch=lambda p=path: self.fetched.append(p) or self.files[p],
            )  # fmt: skip


# ---------------------------------------------------------------- engine
def test_mirror_adds_updates_and_skips_unchanged(drive):
    src = FakeSource({"a.md": b"# Alpha\nrefund policy\n", "deep/b.txt": b"beta"})
    events = []
    report = sync(drive, src, "/mirror", on_event=lambda *e: events.append(e))
    assert report.added == ["/mirror/a.md", "/mirror/deep/b.txt"] and not report.failed
    assert ("added", "/mirror/a.md", "") in events
    assert drive.read("/mirror/a.md").lines == ["# Alpha", "refund policy"]
    assert drive.stat("/mirror/a.md").metadata == {
        "sync_source": "fake://one", "sync_etag": str(hash(src.files["a.md"]))}  # fmt: skip
    assert [h.path for h in drive.search("refund", mode="keyword").hits] == ["/mirror/a.md"]

    src.fetched.clear()
    again = sync(drive, src, "/mirror")
    assert again.unchanged == 2 and not again.added and src.fetched == []  # nothing downloaded

    src.files["a.md"] = b"# Alpha\nchanged\n"
    third = sync(drive, src, "/mirror")
    assert third.updated == ["/mirror/a.md"] and third.unchanged == 1
    assert src.fetched == ["a.md"] and drive.read("/mirror/a.md").lines[1] == "changed"
    assert third.summary() == "0 added, 1 updated, 1 unchanged"


def test_delete_only_removes_what_this_source_created(drive):
    src = FakeSource({"keep.txt": b"k", "gone.txt": b"g"})
    sync(drive, src, "/m")
    drive.write("/m/mine.txt", "written by a person")
    del src.files["gone.txt"]
    assert sync(drive, src, "/m").deleted == []  # not asked to delete
    assert drive.exists("/m/gone.txt")
    dry = sync(drive, src, "/m", delete=True, dry_run=True)
    assert dry.deleted == ["/m/gone.txt"] and drive.exists("/m/gone.txt")
    report = sync(drive, src, "/m", delete=True)
    assert report.deleted == ["/m/gone.txt"]
    assert sorted(f.path for f in drive.glob("**")) == ["/m/keep.txt", "/m/mine.txt"]


def test_an_empty_listing_never_wipes_the_mirror(drive):
    src = FakeSource({"a.txt": b"a"})
    sync(drive, src, "/m")
    src.files.clear()  # a typo in the prefix, or permissions lost
    assert sync(drive, src, "/m", delete=True).deleted == [] and drive.exists("/m/a.txt")


def test_a_failed_listing_deletes_nothing(drive):
    class Broken(FakeSource):
        def iter_files(self):
            yield from super().iter_files()
            raise SourceError("listing stopped half way")

    src = Broken({"a.txt": b"a", "b.txt": b"b"})
    sync(drive, FakeSource(dict(src.files) | {"c.txt": b"c"}), "/m")
    with pytest.raises(SourceError):
        sync(drive, src, "/m", delete=True)
    assert drive.exists("/m/c.txt")  # an incomplete listing is no proof of deletion


def test_existing_files_are_not_overwritten_unless_asked(drive):
    drive.write("/m/notes.txt", "hand written")
    src = FakeSource({"notes.txt": b"from the source"})
    report = sync(drive, src, "/m")
    assert "not created by this sync" in report.failed["/m/notes.txt"]
    assert drive.read("/m/notes.txt").lines == ["hand written"]
    assert sync(drive, src, "/m", overwrite=True).updated == ["/m/notes.txt"]
    assert drive.read("/m/notes.txt").lines == ["from the source"]


def test_bad_entries_do_not_stop_the_run(tmp_path):
    from agentdocs.service import Engine
    from helpers import make_settings

    class Mixed(Source):
        id = "fake://mixed"

        def iter_files(self):
            def boom():
                raise OSError("connection reset")

            yield RemoteFile("ok.txt", "1", lambda: b"fine", size=4)
            yield RemoteFile("huge.bin", "1", lambda: b"", size=5 * 1024 * 1024)
            yield RemoteFile("bad\x1bname.txt", "1", lambda: b"x", size=1)
            yield RemoteFile("flaky.txt", "1", boom, size=1)
            yield RemoteFile("form", "", lambda: b"", skip="Google form cannot be exported")

    with Engine(make_settings(tmp_path, max_file_mb=1), embedder=None) as engine:
        report = sync(engine.drive(), Mixed(), "/")
    assert report.added == ["/ok.txt"]
    assert report.skipped == {"/huge.bin": "larger than 1 MB",
                              "/form": "Google form cannot be exported"}  # fmt: skip
    assert set(report.failed) == {"bad\x1bname.txt", "/flaky.txt"}
    assert "connection reset" in report.failed["/flaky.txt"]
    assert "2 skipped, 2 failed" in report.summary()


def test_open_source():
    for bad in ("", "ftp://x", "./folder", "s3://", "gdrive://bad id"):
        with pytest.raises(InvalidRequest):
            open_source(bad)


# ---------------------------------------------------------------- S3
@pytest.fixture
def bucket(monkeypatch):
    boto3 = pytest.importorskip("boto3")
    moto = pytest.importorskip("moto")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("AGENTDOCS_S3_ENDPOINT", raising=False)
    with moto.mock_aws():
        s3 = boto3.client("s3")
        s3.create_bucket(Bucket="corp-docs")
        s3.put_object(Bucket="corp-docs", Key="reports/2024/q1.md", Body=b"# Q1\nrevenue grew\n")
        s3.put_object(Bucket="corp-docs", Key="reports/2024/", Body=b"")  # folder placeholder
        s3.put_object(Bucket="corp-docs", Key="reports/summary.csv", Body=b"a,b\n1,2\n")
        s3.put_object(Bucket="corp-docs", Key="other/secret.txt", Body=b"not under the prefix")
        yield s3


def test_s3_source_mirrors_a_prefix(drive, bucket):
    src = open_source("s3://corp-docs/reports/")
    assert isinstance(src, S3Source) and src.id == "s3://corp-docs/reports"
    report = sync(drive, src, "/reports")
    assert sorted(report.added) == ["/reports/2024/q1.md", "/reports/summary.csv"]
    assert drive.read("/reports/2024/q1.md").lines == ["# Q1", "revenue grew"]
    assert drive.read("/reports/summary.csv").lines == ["a,b", "1,2"]
    assert sync(drive, "s3://corp-docs/reports", "/reports").unchanged == 2

    bucket.put_object(Bucket="corp-docs", Key="reports/2024/q1.md", Body=b"# Q1\nrevenue fell\n")
    bucket.delete_object(Bucket="corp-docs", Key="reports/summary.csv")
    report = sync(drive, src, "/reports", delete=True)
    assert report.updated == ["/reports/2024/q1.md"] and report.deleted == ["/reports/summary.csv"]
    assert list(drive.grep("revenue fell").counts) == ["/reports/2024/q1.md"]

    whole = sync(drive, "s3://corp-docs", "/all")
    assert "/all/other/secret.txt" in whole.added and len(whole.added) == 2


def test_s3_listing_errors_are_reported(drive, bucket):
    with pytest.raises(SourceError, match="cannot list s3://no-such-bucket"):
        sync(drive, "s3://no-such-bucket/x", "/x")


# ---------------------------------------------------------------- Google Drive
DOC, SHEET, FORM = (f"application/vnd.google-apps.{t}" for t in ("document", "spreadsheet", "form"))


class FakeDrive:
    """Answers the three Drive API calls the source makes, from an in-memory tree."""

    def __init__(self, folders: dict[str, list[dict]], content: dict[str, bytes], page_size=2):
        self.folders, self.content, self.page_size = folders, content, page_size
        self.calls: list[tuple[str, dict]] = []
        self.markdown_export = True

    def __call__(self, url: str, params: dict) -> bytes:
        self.calls.append((url, params))
        if url == API:
            parent = params["q"].split("'")[1]
            assert params["q"] == f"'{parent}' in parents and trashed = false"
            assert params["supportsAllDrives"] == "true"
            if parent not in self.folders:
                raise SourceError("Google Drive API error 404: File not found")
            start = int(params.get("pageToken", 0))
            page = {"files": self.folders[parent][start : start + self.page_size]}
            if start + self.page_size < len(self.folders[parent]):
                page["nextPageToken"] = str(start + self.page_size)
            return json.dumps(page).encode()
        file_id = url[len(API) + 1 :].split("/")[0]
        if url.endswith("/export"):
            if params["mimeType"] == "text/markdown" and not self.markdown_export:
                raise SourceError("Google Drive API error 400: conversion not supported")
            return self.content[file_id + ":" + params["mimeType"]]
        assert params["alt"] == "media"
        return self.content[file_id]


def make_fake_drive():
    xlsx = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    docx = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    folders = {
        "ROOT": [
            {"id": "f1", "name": "Plans", "mimeType": FOLDER},
            {"id": "d1", "name": "Roadmap", "mimeType": DOC, "version": "7",
             "modifiedTime": "2026-01-02T00:00:00Z"},
            {"id": "p1", "name": "notes.txt", "mimeType": "text/plain", "size": "11",
             "md5Checksum": "aaa"},
            {"id": "p2", "name": "notes.txt", "mimeType": "text/plain", "size": "9",
             "md5Checksum": "bbb"},
            {"id": "q1", "name": "Survey", "mimeType": FORM},
        ],
        "f1": [
            {"id": "s1", "name": "Budget 24/25", "mimeType": SHEET, "version": "3",
             "modifiedTime": "2026-01-03T00:00:00Z"},
            {"id": "f1", "name": "loop", "mimeType": FOLDER},  # a cycle must not hang the walk
        ],
    }  # fmt: skip
    content = {
        "d1:text/markdown": b"# Roadmap\n\nShip the sync connector.\n",
        "d1:" + docx: b"not-a-real-docx",
        "p1": b"first notes",
        "p2": b"duplicate",
        "s1:" + xlsx: b"not-a-real-xlsx",
    }
    return FakeDrive(folders, content)


def test_gdrive_walks_exports_and_names_things_safely(drive):
    api = make_fake_drive()
    src = GoogleDriveSource("ROOT", transport=api)
    report = sync(drive, src, "/gd")
    assert sorted(report.added) == [
        "/gd/Plans/Budget 24_25.xlsx",  # `/` in a name cannot become a directory
        "/gd/Roadmap.md",  # a Google Doc, exported as Markdown
        "/gd/notes (p2).txt",  # the second of two files with the same name
        "/gd/notes.txt",
    ]
    assert report.skipped == {"/gd/Survey": "Google form cannot be exported"} and not report.failed
    assert drive.read("/gd/Roadmap.md").lines[0] == "# Roadmap"
    assert [h.path for h in drive.search("sync connector", mode="keyword").hits] == [
        "/gd/Roadmap.md"]  # fmt: skip
    assert drive.stat("/gd/notes.txt").metadata["sync_etag"] == "aaa"
    assert any("pageToken" in params for _, params in api.calls)  # followed the pages

    api.calls.clear()
    assert sync(drive, src, "/gd").unchanged == 4
    assert all(url == API for url, _ in api.calls)  # listing only, no downloads

    api.folders["ROOT"][1]["version"] = "8"  # the Doc was edited
    api.content["d1:text/markdown"] = b"# Roadmap\n\nShipped.\n"
    del api.folders["ROOT"][3]  # the duplicate was removed
    report = sync(drive, src, "/gd", delete=True)
    assert report.updated == ["/gd/Roadmap.md"] and report.deleted == ["/gd/notes (p2).txt"]
    assert drive.read("/gd/Roadmap.md").lines[-1] == "Shipped."


def test_gdrive_falls_back_to_docx_when_markdown_export_fails(drive):
    api = make_fake_drive()
    api.markdown_export = False
    src = GoogleDriveSource("ROOT", transport=api)
    files = {f.path: f for f in src.iter_files()}
    assert files["Roadmap.md"].fetch() == b"not-a-real-docx"


def test_gdrive_errors(drive, monkeypatch):
    with pytest.raises(SourceError, match="File not found"):
        sync(drive, GoogleDriveSource("MISSING", transport=make_fake_drive()), "/gd")
    with pytest.raises(InvalidRequest, match="invalid Google Drive folder id"):
        GoogleDriveSource("a' or '1")
    monkeypatch.setenv("AGENTDOCS_GDRIVE_TOKEN", "ya29.token")
    for url in ("gdrive://1AbC_d-9", "gdrive:1AbC_d-9",
                "https://drive.google.com/drive/folders/1AbC_d-9?usp=sharing",
                "https://drive.google.com/drive/u/0/folders/1AbC_d-9"):  # fmt: skip
        src = open_source(url)
        assert isinstance(src, GoogleDriveSource) and src.id == "gdrive://1AbC_d-9"


def test_gdrive_http_transport_sends_the_token_and_reads_errors(monkeypatch):
    import io
    import urllib.error

    from agentdocs.sync import gdrive

    seen = []

    def fake_urlopen(request, timeout=None):
        seen.append((request.full_url, request.headers.get("Authorization")))
        if "missing" in request.full_url:
            body = json.dumps({"error": {"message": "File not found: missing.",
                                         "errors": [{"reason": "notFound"}]}}).encode()  # fmt: skip
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(body))
        return io.BytesIO(b"payload")

    monkeypatch.setattr(gdrive.urllib.request, "urlopen", fake_urlopen)
    get = gdrive._http_transport(lambda: "tok")
    assert get(gdrive.API + "/abc", {"alt": "media"}) == b"payload"
    assert seen[0] == (gdrive.API + "/abc?alt=media", "Bearer tok")
    with pytest.raises(SourceError, match="404: File not found: missing. notFound"):
        get(gdrive.API + "/missing", {})
    assert len(seen) == 2  # a 404 is final, not retried


# ---------------------------------------------------------------- CLI
def test_cli_sync(tmp_path, monkeypatch, bucket):
    for var in ("AGENTDOCS_URL", "AGENTDOCS_API_KEY", "AGENTDOCS_WORKSPACE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AGENTDOCS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AGENTDOCS_EMBEDDINGS", "none")
    run = CliRunner().invoke
    dry = run(main, ["sync", "s3://corp-docs/reports", "--to", "/r", "--dry-run"])
    assert dry.exit_code == 0 and "would be: 2 added" in dry.output
    assert (
        "no files" in run(main, ["ls", "/"]).output.lower() or "/r" not in run(main, ["ls"]).output
    )
    first = run(main, ["sync", "s3://corp-docs/reports", "--to", "/r"])
    assert first.exit_code == 0, first.output
    assert "+ /r/2024/q1.md" in first.output and "2 added, 0 updated, 0 unchanged" in first.output
    second = run(main, ["sync", "s3://corp-docs/reports", "--to", "/r", "--delete"])
    assert "0 added, 0 updated, 2 unchanged" in second.output
    assert "revenue grew" in run(main, ["grep", "revenue"]).output
    remote = run(main, ["--url", "http://localhost:1", "sync", "s3://corp-docs/reports"])
    assert remote.exit_code == 2 and "AGENTDOCS_*" in remote.output
    bad = run(main, ["sync", "ftp://nope"])
    assert bad.exit_code == 1 and "unknown source" in bad.output
