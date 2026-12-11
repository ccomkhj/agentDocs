"""Behaviour every Index backend must have.

Runs against SQLite always, and against PostgreSQL when
AGENTDOCS_TEST_POSTGRES_URL is set (CI does this with a pgvector container).
"""

from __future__ import annotations

import os
import uuid

import numpy as np
import pytest

from agentdocs.errors import Conflict, NotFound
from agentdocs.index import open_index
from agentdocs.models import FAILED, PENDING, READY, ApiKey, Chunk, FileRecord, PathFilter, now
from agentdocs.paths import path_filter

BACKENDS = ["sqlite"] + (["postgres"] if os.environ.get("AGENTDOCS_TEST_POSTGRES_URL") else [])
EMB = "test:4"


@pytest.fixture(params=BACKENDS)
def index(request, tmp_path):
    if request.param == "postgres":
        idx = open_index(os.environ["AGENTDOCS_TEST_POSTGRES_URL"])
    else:
        idx = open_index(str(tmp_path / "index.db"))
    yield idx
    idx.close()


@pytest.fixture
def ws():
    # A fresh workspace per test keeps tests isolated on a shared database.
    return "t" + uuid.uuid4().hex[:12]


def rec(path: str, size: int = 10) -> FileRecord:
    return FileRecord(path=path, size=size, sha256="0" * 64, content_type="text/plain",
                      blob_key="blob-" + uuid.uuid4().hex, status=PENDING)  # fmt: skip


def unit(*v: float) -> np.ndarray:
    a = np.asarray(v, dtype=np.float32)
    return a / np.linalg.norm(a)


def add(index, ws, path, text, vectors=None, *, chunks=None, embedder=EMB):
    """Store a file with one chunk per paragraph."""
    r = rec(path, len(text))
    index.put_file(ws, r)
    if chunks is None:
        chunks, line = [], 1
        for i, para in enumerate(text.split("\n\n")):
            n = para.count("\n") + 1
            chunks.append(Chunk(i, line, line + n - 1, para, "H"))
            line += n + 1
    assert index.set_content(
        ws, path, r.version, text=text, chunks=chunks,
        vectors=None if vectors is None else np.stack(vectors),
        embedder=embedder, kind="text", status=READY,
    )  # fmt: skip
    return r


# ---------------------------------------------------------------- files
def test_put_get_roundtrip(index, ws):
    r = rec("/a/b.txt")
    r.metadata = {"source": "test", "n": 1}
    assert index.put_file(ws, r) is None
    got = index.get_file(ws, "/a/b.txt")
    assert got.path == "/a/b.txt" and got.status == PENDING and got.version == 1
    assert got.metadata == {"source": "test", "n": 1}
    assert got.blob_key == r.blob_key
    assert index.get_file(ws, "/missing") is None
    assert index.get_text(ws, "/a/b.txt") is None
    assert index.pending_files() and (ws, "/a/b.txt") in [tuple(p) for p in index.pending_files()]


def test_replace_bumps_version_keeps_created_and_drops_content(index, ws):
    first = add(index, ws, "/f.txt", "alpha bravo", [unit(1, 0, 0, 0)])
    assert index.get_file(ws, "/f.txt").lines == 1
    second = rec("/f.txt")
    second.created_at = now() + 1000
    old = index.put_file(ws, second)
    assert old.blob_key == first.blob_key and old.version == 1
    got = index.get_file(ws, "/f.txt")
    assert got.version == 2 and got.created_at == pytest.approx(first.created_at)
    assert got.status == PENDING and got.chunks == 0 and got.lines is None
    assert index.get_text(ws, "/f.txt") is None
    assert index.search_keyword(ws, "alpha", PathFilter(), 10) == []
    assert index.search_vector(ws, unit(1, 0, 0, 0), EMB, PathFilter(), 10) == []


def test_set_content_is_ignored_for_stale_versions(index, ws):
    r1 = rec("/f.txt")
    index.put_file(ws, r1)
    r2 = rec("/f.txt")
    index.put_file(ws, r2)
    stale = index.set_content(ws, "/f.txt", r1.version, text="old", chunks=[Chunk(0, 1, 1, "old")],
                              vectors=None, embedder=None, kind="text", status=READY)  # fmt: skip
    assert stale is False
    assert index.get_text(ws, "/f.txt") is None
    assert not index.set_content(ws, "/gone.txt", 1, text="x", chunks=[], vectors=None,
                                 embedder=None, kind="text", status=READY)  # fmt: skip


def test_content_fields(index, ws):
    add(index, ws, "/f.md", "one\ntwo\n\nthree\n", [unit(1, 0, 0, 0), unit(0, 1, 0, 0)])
    got = index.get_file(ws, "/f.md")
    assert (got.status, got.kind, got.lines, got.chunks, got.embedder) == (READY, "text", 4, 2, EMB)
    assert index.get_text(ws, "/f.md") == "one\ntwo\n\nthree\n"
    chunks = index.get_chunks(ws, "/f.md")
    assert [(c.ord, c.start_line, c.end_line, c.text, c.heading) for c in chunks] == [
        (0, 1, 2, "one\ntwo", "H"), (1, 4, 5, "three\n", "H")]  # fmt: skip


def test_failed_status_and_no_vectors(index, ws):
    r = rec("/bad.pdf")
    index.put_file(ws, r)
    index.set_content(ws, "/bad.pdf", r.version, text=None, chunks=[Chunk(0, 0, 0, "", "")],
                      vectors=None, embedder=EMB, kind="pdf", status=FAILED, error="boom")  # fmt: skip
    got = index.get_file(ws, "/bad.pdf")
    assert (got.status, got.error, got.lines, got.embedder, got.kind) == (
        FAILED, "boom", None, None, "pdf")  # fmt: skip


def test_list_files_filters_order_and_paging(index, ws):
    for p in ["/b.txt", "/a.txt", "/docs/x.md", "/docs/deep/y.md", "/docsx/z.md", "/docs/q.pdf"]:
        add(index, ws, p, "t")
    all_paths = [f.path for f in index.list_files(ws, PathFilter())]
    assert all_paths == sorted(all_paths) and len(all_paths) == 6
    under = [f.path for f in index.list_files(ws, PathFilter(prefix="/docs/"))]
    assert under == ["/docs/deep/y.md", "/docs/q.pdf", "/docs/x.md"]
    md = [f.path for f in index.list_files(ws, path_filter("/docs", "*.md"))]
    assert md == ["/docs/deep/y.md", "/docs/x.md"]
    top = [f.path for f in index.list_files(ws, path_filter("/", "/*.txt"))]
    assert top == ["/a.txt", "/b.txt"]
    assert [f.path for f in index.list_files(ws, PathFilter(), limit=2, offset=2)] == all_paths[2:4]
    newest = index.list_files(ws, PathFilter(), order="updated", limit=1)[0]
    assert newest.updated_at == max(f.updated_at for f in index.list_files(ws, PathFilter()))


def test_list_dir(index, ws):
    add(index, ws, "/readme.md", "hello\nworld")
    add(index, ws, "/docs/a.md", "x" * 5)
    add(index, ws, "/docs/sub/b.md", "x" * 7)
    add(index, ws, "/docsx/c.md", "x")
    add(index, ws, "/유니코드/파일.md", "x")
    root = {e.name: e for e in index.list_dir(ws, "/")}
    assert set(root) == {"readme.md", "docs", "docsx", "유니코드"}
    assert root["docs"].is_dir and root["docs"].files == 2 and root["docs"].size == 12
    assert root["docs"].path == "/docs"
    f = root["readme.md"]
    assert (f.is_dir, f.path, f.kind, f.lines, f.size) == (False, "/readme.md", "text", 2, 11)
    docs = {e.name: e for e in index.list_dir(ws, "/docs/")}
    assert set(docs) == {"a.md", "sub"} and docs["sub"].path == "/docs/sub"
    assert index.list_dir(ws, "/nothing/") == []
    assert [e.name for e in index.list_dir(ws, "/유니코드/")] == ["파일.md"]


def test_delete(index, ws):
    r = add(index, ws, "/f.txt", "needle in a haystack", [unit(1, 0, 0, 0)])
    gone = index.delete_file(ws, "/f.txt")
    assert gone.blob_key == r.blob_key
    assert index.get_file(ws, "/f.txt") is None
    assert index.delete_file(ws, "/f.txt") is None
    assert index.search_keyword(ws, "needle", PathFilter(), 10) == []
    assert index.search_vector(ws, unit(1, 0, 0, 0), EMB, PathFilter(), 10) == []
    assert list(index.iter_text(ws, PathFilter(), ["needle"])) == []


def test_move(index, ws):
    add(index, ws, "/old/name.txt", "needle here", [unit(1, 0, 0, 0)])
    add(index, ws, "/taken.txt", "other")
    moved = index.move_file(ws, "/old/name.txt", "/new/renamed.txt")
    assert moved.path == "/new/renamed.txt"
    assert index.get_file(ws, "/old/name.txt") is None
    assert index.get_text(ws, "/new/renamed.txt") == "needle here"
    assert [h.path for h in index.search_keyword(ws, "needle", PathFilter(), 5)] == [
        "/new/renamed.txt"]  # fmt: skip
    # The file name itself is searchable, under its new name only.
    assert [h.path for h in index.search_keyword(ws, "renamed", PathFilter(), 5)] == [
        "/new/renamed.txt"]  # fmt: skip
    assert index.search_keyword(ws, "name", PathFilter(), 5) == []
    assert [h.path for h in index.search_vector(ws, unit(1, 0, 0, 0), EMB, PathFilter(), 5)] == [
        "/new/renamed.txt"]  # fmt: skip
    with pytest.raises(Conflict):
        index.move_file(ws, "/new/renamed.txt", "/taken.txt")
    with pytest.raises(NotFound):
        index.move_file(ws, "/nope", "/x")


# ---------------------------------------------------------------- keyword
def test_keyword_ranking_and_fields(index, ws):
    add(index, ws, "/a.md", "The quick brown fox.\n\nPayment retries use exponential backoff.")
    add(index, ws, "/b.md", "Retries retries retries: everything about retrying payments.")
    add(index, ws, "/c.md", "Nothing relevant in this one.")
    hits = index.search_keyword(ws, "payment retries", PathFilter(), 10)
    assert {h.path for h in hits} == {"/a.md", "/b.md"}
    assert all(h.score > 0 for h in hits)
    assert hits == sorted(hits, key=lambda h: -h.score)
    a = next(h for h in hits if h.path == "/a.md")
    assert (a.start_line, a.end_line, a.heading) == (3, 3, "H")
    assert a.text == "Payment retries use exponential backoff."


def test_keyword_any_term_matches_and_stemming(index, ws):
    add(index, ws, "/a.md", "We are configuring the servers.")
    add(index, ws, "/b.md", "Totally different topic: gardening.")
    # OR semantics: one matching term is enough; stemming: configure ~ configuring.
    assert [h.path for h in index.search_keyword(ws, "how to configure kubernetes", PathFilter(),
                                                 10)] == ["/a.md"]  # fmt: skip
    assert index.search_keyword(ws, "zzzunknownzzz", PathFilter(), 10) == []
    assert index.search_keyword(ws, "   ", PathFilter(), 10) == []
    assert index.search_keyword(ws, '"" ()*:^', PathFilter(), 10) == []


def test_keyword_survives_hostile_queries(index, ws):
    add(index, ws, "/a.md", "plain text about NEAR and OR operators AND such")
    for q in ['"unbalanced', "a AND", "NEAR(", "col:value", "x* -y ^z", "(((", "'; DROP TABLE"]:
        index.search_keyword(ws, q, PathFilter(), 5)  # must not raise


def test_keyword_phrase(index, ws):
    add(index, ws, "/a.md", "the service level agreement is strict")
    add(index, ws, "/b.md", "agreement on the level of service")
    hits = index.search_keyword(ws, '"service level agreement"', PathFilter(), 10)
    assert [h.path for h in hits] == ["/a.md"]


def test_keyword_matches_file_names_and_non_ascii(index, ws):
    add(index, ws, "/reports/q3-budget.md", "numbers and tables")
    add(index, ws, "/ko.md", "문서 검색을 지원합니다")
    assert [h.path for h in index.search_keyword(ws, "budget", PathFilter(), 5)] == [
        "/reports/q3-budget.md"]  # fmt: skip
    assert [h.path for h in index.search_keyword(ws, "검색", PathFilter(), 5)] == ["/ko.md"]


def test_keyword_respects_filters_and_workspaces(index, ws):
    add(index, ws, "/docs/a.md", "shared term")
    add(index, ws, "/docs/b.txt", "shared term")
    add(index, ws, "/other/c.md", "shared term")
    other_ws = ws + "x"
    add(index, other_ws, "/docs/z.md", "shared term")
    paths = lambda flt: sorted(h.path for h in index.search_keyword(ws, "shared", flt, 10))  # noqa: E731
    assert paths(PathFilter()) == ["/docs/a.md", "/docs/b.txt", "/other/c.md"]
    assert paths(PathFilter(prefix="/docs/")) == ["/docs/a.md", "/docs/b.txt"]
    assert paths(path_filter("/", "*.md")) == ["/docs/a.md", "/other/c.md"]
    assert [h.path for h in index.search_keyword(other_ws, "shared", PathFilter(), 10)] == [
        "/docs/z.md"]  # fmt: skip
    assert len(index.search_keyword(ws, "shared", PathFilter(), 2)) == 2


# ---------------------------------------------------------------- vectors
def test_vector_ranking(index, ws):
    add(index, ws, "/x.md", "x axis\n\nmostly x", [unit(1, 0, 0, 0), unit(0.9, 0.1, 0, 0)])
    add(index, ws, "/y.md", "y axis", [unit(0, 1, 0, 0)])
    add(index, ws, "/none.md", "no vector")
    hits = index.search_vector(ws, unit(1, 0, 0, 0), EMB, PathFilter(), 10)
    assert [(h.path, h.start_line) for h in hits] == [("/x.md", 1), ("/x.md", 3), ("/y.md", 1)]
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)
    assert hits[2].score == pytest.approx(0.0, abs=1e-4)
    assert hits[0].text == "x axis" and hits[0].heading == "H"
    assert len(index.search_vector(ws, unit(1, 0, 0, 0), EMB, PathFilter(), 1)) == 1


def test_vector_filters_workspaces_and_embedder_ids(index, ws):
    add(index, ws, "/docs/a.md", "a", [unit(1, 0, 0, 0)])
    add(index, ws, "/other/b.md", "b", [unit(1, 0, 0, 0)])
    add(index, ws, "/docs/old.md", "old model", [unit(1, 0, 0, 0)], embedder="other:4")
    add(index, ws + "x", "/docs/z.md", "z", [unit(1, 0, 0, 0)])
    q = unit(1, 0, 0, 0)
    assert sorted(h.path for h in index.search_vector(ws, q, EMB, PathFilter(), 10)) == [
        "/docs/a.md", "/other/b.md"]  # fmt: skip
    assert [h.path for h in index.search_vector(ws, q, EMB, PathFilter(prefix="/docs/"), 10)] == [
        "/docs/a.md"]  # fmt: skip
    assert [h.path for h in index.search_vector(ws, q, EMB, path_filter("/", "b.*"), 10)] == [
        "/other/b.md"]  # fmt: skip
    assert index.search_vector(ws, q, "unknown:4", PathFilter(), 10) == []
    assert index.search_vector(ws + "nope", q, EMB, PathFilter(), 10) == []


def test_vector_index_sees_new_writes(index, ws):
    q = unit(0, 0, 1, 0)
    assert index.search_vector(ws, q, EMB, PathFilter(), 5) == []
    add(index, ws, "/a.md", "a", [unit(0, 0, 1, 0)])
    assert [h.path for h in index.search_vector(ws, q, EMB, PathFilter(), 5)] == ["/a.md"]
    add(index, ws, "/b.md", "b", [unit(0, 0, 1, 0)])
    assert len(index.search_vector(ws, q, EMB, PathFilter(), 5)) == 2


def test_set_vectors_and_files_to_embed(index, ws):
    add(index, ws, "/a.md", "one\n\ntwo")  # no vectors yet
    add(index, ws, "/b.md", "three", [unit(1, 0, 0, 0)])
    todo = [tuple(t) for t in index.files_to_embed(EMB, 100) if t[0] == ws]
    assert todo == [(ws, "/a.md")]
    r = index.get_file(ws, "/a.md")
    assert not index.set_vectors(ws, "/a.md", r.version + 1, np.stack([unit(0, 1, 0, 0)] * 2), EMB)
    assert not index.set_vectors(ws, "/a.md", r.version, np.stack([unit(0, 1, 0, 0)]), EMB)
    assert index.set_vectors(ws, "/a.md", r.version, np.stack([unit(0, 1, 0, 0)] * 2), EMB)
    assert [t for t in index.files_to_embed(EMB, 100) if t[0] == ws] == []
    assert len(index.search_vector(ws, unit(0, 1, 0, 0), EMB, PathFilter(prefix="/a.md"), 5)) == 2
    # A different model makes every file stale again.
    assert {tuple(t) for t in index.files_to_embed("new:8", 100) if t[0] == ws} == {
        (ws, "/a.md"), (ws, "/b.md")}  # fmt: skip


# ---------------------------------------------------------------- grep feed
def test_iter_text_prefilter_never_drops_a_containing_file(index, ws):
    add(index, ws, "/a.py", "def my_function(x):\n    return 100%")
    add(index, ws, "/b.py", "MY_FUNCTION = 1")
    add(index, ws, "/c.py", "unrelated")
    add(index, ws, "/d.bin", "x")
    index.put_file(ws, rec("/e.png"))  # no text at all

    def got(literals, flt=None):
        return [p for p, _ in index.iter_text(ws, flt or PathFilter(), literals)]

    assert got(None) == ["/a.py", "/b.py", "/c.py", "/d.bin"]  # path order, text files only
    assert set(got(["my_function"])) >= {"/a.py", "/b.py"} and "/c.py" not in got(["my_function"])
    assert "/a.py" in got(["100%"])
    assert got(["def my", "return"]) == ["/a.py"]
    assert got(["zzzzzz"]) == []
    assert got(["my_function"], path_filter("/", "b.*")) == ["/b.py"]
    assert dict(index.iter_text(ws, PathFilter(), ["MY_FUNCTION"]))["/b.py"] == "MY_FUNCTION = 1"


# ---------------------------------------------------------------- misc
def test_stats_and_workspaces(index, ws):
    assert index.stats(ws)["files"] == 0
    add(index, ws, "/a.md", "one\n\ntwo", [unit(1, 0, 0, 0), unit(0, 1, 0, 0)])
    add(index, ws, "/b.md", "three")
    index.put_file(ws, rec("/pending.bin", 7))
    s = index.stats(ws)
    assert (s["files"], s["chunks"], s["embedded_chunks"], s["pending"], s["failed"]) == (
        3, 3, 2, 1, 0)  # fmt: skip
    assert s["bytes"] == 8 + 5 + 7
    assert ws in index.workspaces()


def test_api_keys(index):
    key = ApiKey(uuid.uuid4().hex[:12], "ci", "team-a", True, now())
    token_hash = uuid.uuid4().hex
    index.create_key(key, token_hash)
    found = index.find_key(token_hash)
    assert (found.id, found.name, found.workspace, found.read_only) == (
        key.id, "ci", "team-a", True)  # fmt: skip
    assert index.find_key("nope") is None
    assert key.id in [k.id for k in index.list_keys()]
    assert index.delete_key(key.id) is True
    assert index.delete_key(key.id) is False
    assert index.find_key(token_hash) is None


def test_query_terms():
    from agentdocs.index.base import query_terms

    assert query_terms("What happens when a card payment FAILS?") == (
        ["happens", "card", "payment", "fails"], [])  # fmt: skip
    assert query_terms('refund "terms of service" refund') == (["refund"], ["terms of service"])
    assert query_terms("to be or not to be") == (["to", "be", "or", "not"], [])  # all stopwords
    assert query_terms('"to be"') == ([], ["to be"])
    assert query_terms("  ") == ([], [])
    assert len(query_terms(" ".join(f"w{i}" for i in range(100)))[0]) == 32


def test_move_dir_is_atomic(index, ws):
    add(index, ws, "/src/a.txt", "needle one", [unit(1, 0, 0, 0)])
    add(index, ws, "/src/deep/b.txt", "needle two")
    add(index, ws, "/srcx.txt", "not part of the directory")
    add(index, ws, "/taken/deep/b.txt", "already here")
    with pytest.raises(Conflict):
        index.move_dir(ws, "/src", "/taken")
    assert index.get_file(ws, "/src/a.txt") and index.get_file(ws, "/taken/a.txt") is None
    assert index.move_dir(ws, "/src", "/dst/new") == 2
    assert [f.path for f in index.list_files(ws, PathFilter(prefix="/dst/"))] == [
        "/dst/new/a.txt", "/dst/new/deep/b.txt"]  # fmt: skip
    assert index.get_file(ws, "/srcx.txt") and index.get_text(ws, "/dst/new/a.txt") == "needle one"
    assert sorted(h.path for h in index.search_keyword(ws, "needle", PathFilter(), 5)) == [
        "/dst/new/a.txt", "/dst/new/deep/b.txt"]  # fmt: skip
    assert [h.path for h in index.search_keyword(ws, "new", PathFilter(), 5)]  # path is indexed
    assert [h.path for h in index.search_vector(ws, unit(1, 0, 0, 0), EMB, PathFilter(), 5)] == [
        "/dst/new/a.txt"]  # fmt: skip
    assert index.move_dir(ws, "/nothing", "/x") == 0


def test_put_file_expect_version(index, ws):
    add(index, ws, "/a.txt", "v1")
    with pytest.raises(Conflict):
        index.put_file(ws, rec("/a.txt"), expect_version=7)
    with pytest.raises(Conflict):
        index.put_file(ws, rec("/missing.txt"), expect_version=1)
    assert index.get_text(ws, "/a.txt") == "v1"  # a refused write changes nothing
    index.put_file(ws, rec("/a.txt"), expect_version=1)
    assert index.get_file(ws, "/a.txt").version == 2


def test_iter_text_odd_case_files_are_always_candidates(index, ws):
    add(index, ws, "/plain.txt", "the secret plan")
    add(index, ws, "/long-s.txt", "the \u017fecret plan")  # matches /secret/i, not LIKE
    add(index, ws, "/other.txt", "nothing to see")

    def paths_for(**kw):
        return [p for p, _ in index.iter_text(ws, PathFilter(), ["secret"], **kw)]

    assert paths_for() == ["/plain.txt"]
    assert paths_for(odd_case=True) == ["/long-s.txt", "/plain.txt"]
    index.put_file(ws, rec("/long-s.txt"))  # replaced: the flag goes with the old text
    assert paths_for(odd_case=True) == ["/plain.txt"]


def test_readers_never_see_another_workspace(index, ws):
    """An id freed by one workspace must not resurface with another's content."""
    other = ws + "x"
    add(index, ws, "/a1.txt", "alpha one")
    add(index, ws, "/zz-last.txt", "alpha last")
    it = index.iter_text(ws, PathFilter())
    assert next(it) == ("/a1.txt", "alpha one")
    index.delete_file(ws, "/zz-last.txt")
    add(index, other, "/secret.txt", "TENANT-B SECRET", [unit(1, 0, 0, 0)])
    # A backend may still serve the deleted file from the batch it had fetched.
    assert all(text == "alpha last" for _, text in it)
    assert index.search_vector(ws, unit(1, 0, 0, 0), EMB, PathFilter(), 5) == []
