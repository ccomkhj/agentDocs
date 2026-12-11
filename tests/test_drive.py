from __future__ import annotations

import io
import time

import pytest

from agentdocs.errors import (
    Conflict,
    InvalidPath,
    InvalidRequest,
    NotFound,
    PermissionDenied,
    TooLarge,
)
from agentdocs.models import FAILED, PENDING, READY
from agentdocs.service import Engine
from helpers import ConceptEmbedder, make_settings


def test_write_read_roundtrip(drive):
    rec = drive.write("notes/todo.md", "# Todo\n- one\n- two\n")
    assert rec.path == "/notes/todo.md" and rec.status == READY and rec.kind == "text"
    assert rec.lines == 3 and rec.content_type == "text/markdown" and rec.version == 1
    r = drive.read("/notes/todo.md")
    assert r.lines == ["# Todo", "- one", "- two"] and r.total_lines == 3 and not r.truncated
    assert drive.read_bytes("/notes/todo.md") == b"# Todo\n- one\n- two\n"
    rec2, stream = drive.download("/notes/todo.md")
    assert b"".join(stream) == b"# Todo\n- one\n- two\n" and rec2.sha256 == rec.sha256


def test_read_window_and_truncation(drive):
    drive.write("/big.txt", "\n".join(f"row {i}" for i in range(1, 101)))
    r = drive.read("/big.txt", offset=10, limit=3)
    assert (r.start, r.lines, r.truncated, r.total_lines) == (
        10, ["row 10", "row 11", "row 12"], True, 100)  # fmt: skip
    assert not drive.read("/big.txt", offset=98, limit=50).truncated
    assert drive.read("/big.txt", offset=500).lines == []


def test_read_clips_enormous_lines(drive):
    drive.write("/min.json", "x" * 50_000 + "\nsecond")
    r = drive.read("/min.json")
    assert len(r.lines[0]) < 2100 and "+48000 chars" in r.lines[0] and r.lines[1] == "second"


def test_overwrite_replaces_content_and_blob(drive):
    first = drive.write("/f.txt", "apple")
    second = drive.write("/f.txt", "banana")
    assert second.version == 2 and second.created_at == pytest.approx(first.created_at)
    assert drive.read("/f.txt").lines == ["banana"]
    assert not drive.grep("apple").counts
    with pytest.raises(KeyError):
        drive.engine.blobs.get(first.blob_key)


def test_binary_files_are_stored_and_findable_by_name(corpus):
    rec = corpus.stat("/assets/logo.png")
    assert rec.kind == "binary" and rec.lines is None and rec.content_type == "image/png"
    with pytest.raises(InvalidRequest, match="no text content"):
        corpus.read("/assets/logo.png")
    assert corpus.read_bytes("/assets/logo.png").startswith(b"\x89PNG")
    hits = corpus.search("logo", mode="keyword").hits
    assert [h.path for h in hits] == ["/assets/logo.png"] and hits[0].text == ""


def test_real_document_formats_are_searchable(drive):
    docx = pytest.importorskip("docx")
    doc = docx.Document()
    doc.add_heading("Vendor contract", level=1)
    doc.add_paragraph("The termination notice period is ninety days.")
    buf = io.BytesIO()
    doc.save(buf)
    rec = drive.put("/legal/contract.docx", buf.getvalue())
    assert rec.kind == "docx" and rec.status == READY and rec.lines >= 2
    assert "# Vendor contract" in drive.read("/legal/contract.docx").lines
    assert drive.grep(r"notice period is \w+ days").counts == {"/legal/contract.docx": 1}
    assert drive.search("termination notice").hits[0].path == "/legal/contract.docx"
    with pytest.raises(InvalidRequest, match="only plain-text"):
        drive.edit("/legal/contract.docx", "ninety", "sixty")


def test_stat_missing_suggests_similar_paths(corpus):
    with pytest.raises(NotFound, match="Did you mean: /handbook/payments.md"):
        corpus.stat("/payments.md")
    with pytest.raises(NotFound):
        corpus.read("/nope/nothing.md")


def test_invalid_paths(drive):
    for bad in ["", "/", "../x", "/a/../../b"]:
        with pytest.raises(InvalidPath):
            drive.write(bad, "x")


def test_ls(corpus):
    root = corpus.ls("/")
    assert [(e.name, e.is_dir) for e in root] == [
        ("assets", True), ("handbook", True), ("notes", True), ("src", True)]  # fmt: skip
    handbook = corpus.ls("/handbook")
    assert [(e.name, e.is_dir) for e in handbook] == [
        ("security", True), ("payments.md", False), ("reliability.md", False)]  # fmt: skip
    assert handbook[0].files == 1 and handbook[1].lines == 8
    assert [e.path for e in corpus.ls("/handbook/payments.md")] == ["/handbook/payments.md"]
    with pytest.raises(NotFound):
        corpus.ls("/missing")
    assert corpus.engine.drive("empty").ls("/") == []


def test_glob(corpus):
    assert {f.path for f in corpus.glob("**/*.md")} == {
        "/handbook/payments.md", "/handbook/reliability.md", "/handbook/security/login.md"}  # fmt: skip
    assert [f.path for f in corpus.glob("*.py")] == ["/src/retry_client.py"]
    assert [f.path for f in corpus.glob("/handbook/*.md", order="path")] == [
        "/handbook/payments.md", "/handbook/reliability.md"]  # fmt: skip
    assert [f.path for f in corpus.glob("*", "/notes")] == ["/notes/pets.txt"]
    assert corpus.glob("*.nope") == []
    # Most recently modified first by default.
    corpus.write("/handbook/payments.md", "updated")
    assert corpus.glob("**/*.md")[0].path == "/handbook/payments.md"


def test_edit(corpus):
    rec = corpus.edit("/handbook/reliability.md", "Max attempts: 5", "Max attempts: 7")
    assert rec.version == 2
    assert "Max attempts: 7" in corpus.read("/handbook/reliability.md").lines
    assert corpus.grep("attempts: 7").counts and not corpus.grep("attempts: 5", glob="*.md").counts
    with pytest.raises(InvalidRequest, match="not found"):
        corpus.edit("/handbook/reliability.md", "does not exist", "x")
    corpus.write("/dup.txt", "a a a")
    with pytest.raises(InvalidRequest, match="3 times"):
        corpus.edit("/dup.txt", "a", "b")
    corpus.edit("/dup.txt", "a", "b", replace_all=True)
    assert corpus.read("/dup.txt").lines == ["b b b"]
    with pytest.raises(InvalidRequest, match="identical"):
        corpus.edit("/dup.txt", "b", "b")


def test_delete(corpus):
    blob = corpus.stat("/notes/pets.txt").blob_key
    assert corpus.delete("/notes/pets.txt") == 1
    assert not corpus.exists("/notes/pets.txt")
    with pytest.raises(KeyError):
        corpus.engine.blobs.get(blob)
    with pytest.raises(NotFound):
        corpus.delete("/notes/pets.txt")
    with pytest.raises(InvalidRequest, match="recursive"):
        corpus.delete("/handbook")
    assert corpus.delete("/handbook", recursive=True) == 3
    assert [e.name for e in corpus.ls("/")] == ["assets", "src"]
    assert not corpus.search("refund").hits


def test_move_file_and_directory(corpus):
    assert corpus.move("/notes/pets.txt", "/archive/animals.txt") == 1
    assert corpus.read("/archive/animals.txt").lines[0].startswith("My cat")
    assert corpus.search("kitten").hits[0].path == "/archive/animals.txt"
    assert corpus.move("/handbook", "/wiki") == 3
    assert {f.path for f in corpus.glob("**/*.md")} == {
        "/wiki/payments.md", "/wiki/reliability.md", "/wiki/security/login.md"}  # fmt: skip
    assert corpus.grep("ORD-1042").counts == {"/wiki/payments.md": 1}
    with pytest.raises(Conflict):
        corpus.move("/archive/animals.txt", "/wiki/payments.md")
    with pytest.raises(NotFound):
        corpus.move("/ghost", "/x")
    with pytest.raises(InvalidRequest):
        corpus.move("/wiki", "/wiki/inner")


def test_read_only_drive(corpus):
    ro = corpus.engine.drive(read_only=True)
    assert ro.search("refund").hits and ro.read("/notes/pets.txt").lines
    for call in (
        lambda: ro.write("/x.txt", "x"),
        lambda: ro.edit("/notes/pets.txt", "cat", "dog"),
        lambda: ro.delete("/notes/pets.txt"),
        lambda: ro.move("/notes/pets.txt", "/y.txt"),
    ):
        with pytest.raises(PermissionDenied):
            call()


def test_workspaces_are_isolated(engine):
    a, b = engine.drive("team-a"), engine.drive("team-b")
    a.write("/secret.md", "the launch code is 0000")
    assert b.ls("/") == [] and not b.search("launch code").hits and not b.grep("launch").counts
    with pytest.raises(NotFound):
        b.read("/secret.md")
    b.write("/secret.md", "different file, same path")
    assert a.read("/secret.md").lines == ["the launch code is 0000"]
    for bad in ["", "Bad Name", "../x", "a" * 65]:
        with pytest.raises(InvalidRequest):
            engine.drive(bad)


def test_file_size_limit(tmp_path):
    with Engine(make_settings(tmp_path, max_file_mb=1), embedder=None) as engine:
        drive = engine.drive()
        drive.put("/ok.bin", b"x" * 1024)
        with pytest.raises(TooLarge):
            drive.put("/big.bin", b"x" * (1024 * 1024 + 1))


def test_background_indexing(drive):
    rec = drive.write("/later.md", "eventually consistent cat", wait=False)
    assert rec.status == PENDING
    deadline = time.time() + 5
    while drive.stat("/later.md").status != READY and time.time() < deadline:
        time.sleep(0.01)
    assert drive.stat("/later.md").status == READY
    assert drive.grep("eventually").counts


def test_pending_files_are_indexed_on_resume(tmp_path):
    settings = make_settings(tmp_path)
    with Engine(settings, embedder=None) as engine:
        drive = engine.drive()
        rec = drive.write("/a.md", "resumable work")
        # Simulate a crash between storing the blob and indexing it.
        rec.status = PENDING
        engine.index.put_file("default", rec)
        assert drive.stat("/a.md").status == PENDING
    with Engine(settings, embedder=None) as engine:
        engine.resume()
        engine._pool.shutdown(wait=True)
        assert engine.drive().stat("/a.md").status == READY
        assert engine.drive().grep("resumable").counts


def test_parser_crash_marks_file_failed_but_keeps_it(drive, monkeypatch):
    import agentdocs.service as service

    def boom(*a, **k):
        raise RuntimeError("parser exploded")

    monkeypatch.setattr(service, "parse", boom)
    rec = drive.put("/weird.xyz", b"data")
    assert rec.status == FAILED and "parser exploded" in rec.error
    assert drive.read_bytes("/weird.xyz") == b"data"
    assert [h.path for h in drive.search("weird", mode="keyword").hits] == ["/weird.xyz"]


def test_changing_the_embedding_model_reembeds(tmp_path):
    settings = make_settings(tmp_path)
    with Engine(settings, embedder=None) as engine:  # keyword-only at first
        engine.drive().write("/cars.md", "An automobile needs fuel.")
        res = engine.drive().search("vehicle")
        assert res.hits == [] and res.mode == "keyword" and "disabled" in res.note
    with Engine(settings, embedder=ConceptEmbedder()) as engine:
        assert engine.reembed() == 1
        assert engine.reembed() == 0
        hits = engine.drive().search("vehicle").hits
        assert [h.path for h in hits] == ["/cars.md"] and hits[0].semantic_rank == 1


def test_reindex_rebuilds_from_blobs(corpus):
    engine = corpus.engine
    before = corpus.stats()
    assert engine.reindex() == before["files"]
    assert corpus.stats() == before
    assert corpus.grep("ORD-1042").counts


def test_stats(corpus):
    s = corpus.stats()
    assert s["files"] == 6 and s["workspace"] == "default" and s["index"] == "sqlite"
    assert s["embeddings"] == "concept:test" and s["embedded_chunks"] == s["chunks"] > 0


def test_a_name_is_never_both_a_file_and_a_directory(drive):
    drive.write("/billing/invoice.md", "# Invoice\n")
    drive.write("/notes.txt", "hello\n")
    with pytest.raises(Conflict, match="is a directory"):
        drive.write("/billing", "now a file?")
    with pytest.raises(Conflict, match="is a file"):
        drive.write("/notes.txt/child.md", "under a file?")
    with pytest.raises(Conflict, match="is a directory"):
        drive.move("/notes.txt", "/billing")
    with pytest.raises(Conflict, match="is a file"):
        drive.move("/billing", "/notes.txt/billing")
    with pytest.raises(Conflict):
        drive.move("/billing", "/notes.txt")
    with pytest.raises(InvalidRequest):
        drive.move("/billing", "/billing/archive")
    # Nothing moved or changed, and ordinary moves still work.
    assert [e.name for e in drive.ls("/")] == ["billing", "notes.txt"]
    assert drive.move("/billing", "/billing-2025") == 1
    assert drive.move("/notes.txt", "/billing-2025/notes.txt") == 1
    assert drive.exists("/billing-2025/invoice.md") and drive.exists("/billing-2025/notes.txt")


def test_ls_sorts_names_case_insensitively(drive):
    for name in ("b.txt", "A.txt", "c.txt", "Zeta/x.txt", "alpha/x.txt"):
        drive.write("/" + name, "x")
    assert [e.name for e in drive.ls("/")] == ["alpha", "Zeta", "A.txt", "b.txt", "c.txt"]


def test_code_comments_are_not_headings(drive):
    drive.write("/deploy.py", "# Deploy script\nimport os\n\n# retry the upload\nprint(os.name)\n")
    drive.write("/config.yaml", "# Settings\nname: demo\n")
    drive.write("/guide.md", "# Guide\n\nRead this first.\n")
    by_path = {h.path: h for h in drive.search("deploy settings guide", mode="keyword").hits}
    assert by_path["/deploy.py"].heading == "" and by_path["/config.yaml"].heading == ""
    assert by_path["/guide.md"].heading == "Guide"


def test_directory_moves_need_a_free_destination(drive):
    drive.write("/a/b/c/1.txt", "one")
    drive.write("/a/b/d.txt", "two")
    drive.write("/a/c", "a file named c")
    with pytest.raises(Conflict):  # would put the directory /a/c next to the file /a/c
        drive.move("/a/b", "/a")
    drive.write("/dst/existing.txt", "x")
    with pytest.raises(Conflict):
        drive.move("/a/b", "/dst")
    assert drive.move("/a/b", "/dst/b") == 2
    assert sorted(f.path for f in drive.glob("**")) == [
        "/a/c", "/dst/b/c/1.txt", "/dst/b/d.txt", "/dst/existing.txt"]  # fmt: skip


def test_names_with_glob_characters_are_literal_scopes(drive):
    drive.write("/app/[id]/page.tsx", "export default function Page() {}\n")
    drive.write("/app/i/page.tsx", "export default function Other() {}\n")
    drive.write("/notes/todo [draft].md", "# Draft\nfunction words\n")
    assert list(drive.grep("function", path="/app/[id]").counts) == ["/app/[id]/page.tsx"]
    assert list(drive.grep("function", path="/app/[id]/page.tsx").counts) == ["/app/[id]/page.tsx"]
    assert [f.path for f in drive.glob("*.tsx", "/app/[id]")] == ["/app/[id]/page.tsx"]
    hits = drive.search("function", path="/notes/todo [draft].md", mode="keyword").hits
    assert [h.path for h in hits] == ["/notes/todo [draft].md"]
    # A glob handed over as the path still works when nothing is stored under that name.
    assert sorted(drive.grep("function", path="/app/*/page.tsx").counts) == [
        "/app/[id]/page.tsx", "/app/i/page.tsx"]  # fmt: skip
    with pytest.raises(InvalidRequest):
        drive.glob("[z-a]")


def test_unsafe_file_names_are_rejected(drive):
    for bad in ("/esc\x1b[2J.txt", "/rtl\u202etxt.exe", "/dir/\U0010ffffhidden.txt"):
        with pytest.raises(InvalidPath):
            drive.write(bad, "x")


def test_edit_refuses_to_overwrite_a_concurrent_change(drive, monkeypatch):
    drive.write("/config.ini", "a=1\nb=1\n")
    real = drive._index.get_text

    def get_text_then_someone_else_writes(workspace, path):
        text = real(workspace, path)
        monkeypatch.setattr(drive._index, "get_text", real)
        drive.write("/config.ini", "a=1\nb=2\n")  # lands between our read and our write
        return text

    monkeypatch.setattr(drive._index, "get_text", get_text_then_someone_else_writes)
    with pytest.raises(Conflict, match="changed by someone else"):
        drive.edit("/config.ini", "a=1", "a=2")
    assert drive.read_bytes("/config.ini") == b"a=1\nb=2\n"
    assert drive.edit("/config.ini", "a=1", "a=2").version == 3
    with pytest.raises(Conflict):
        drive.put("/config.ini", b"x", expect_version=1)


def test_a_download_in_flight_survives_a_replace(drive):
    drive.write("/big.txt", "version one")
    _, stream = drive.download("/big.txt")
    drive.write("/big.txt", "version two")
    assert b"".join(stream) == b"version one"


def test_resume_drains_every_pending_file(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)
    with Engine(settings, embedder=None) as engine:
        drive = engine.drive()
        monkeypatch.setattr(engine, "_process", lambda *a, **k: None)  # "the process died"
        for i in range(7):
            drive.write(f"/f{i}.txt", f"file {i}")
        assert drive.stats()["pending"] == 7
    with Engine(settings, embedder=None) as engine:
        real = engine.index.pending_files
        monkeypatch.setattr(engine.index, "pending_files", lambda limit=1000: real(3))
        engine.resume()
        deadline = time.time() + 10
        while engine.drive().stats()["pending"] and time.time() < deadline:
            time.sleep(0.02)
        assert engine.drive().stats()["pending"] == 0
        assert engine.drive().read("/f6.txt").lines == ["file 6"]


def test_a_missing_blob_fails_the_file_instead_of_leaving_it_pending(drive):
    rec = drive.write("/gone.txt", "hello")
    drive._blobs.delete(rec.blob_key)
    drive.engine._process_stored(drive.workspace, "/gone.txt")
    rec = drive.stat("/gone.txt")
    assert rec.status == FAILED and "missing" in rec.error
