"""PostgreSQL-only behaviour: several replicas on one database, concurrency, locales.

Skipped unless AGENTDOCS_TEST_POSTGRES_URL is set (see docs/postgres.md).
"""

from __future__ import annotations

import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from agentdocs.errors import Conflict
from agentdocs.index import open_index
from agentdocs.models import READY, Chunk, FileRecord, PathFilter

URL = os.environ.get("AGENTDOCS_TEST_POSTGRES_URL")
pytestmark = pytest.mark.skipif(not URL, reason="AGENTDOCS_TEST_POSTGRES_URL is not set")
EMB = "test:4"


@pytest.fixture
def index():
    idx = open_index(URL)
    yield idx
    idx.close()


@pytest.fixture
def ws():
    return "p" + uuid.uuid4().hex[:12]


def rec(path: str, size: int = 10) -> FileRecord:
    return FileRecord(path=path, size=size, sha256="0" * 64, content_type="text/plain",
                      blob_key="blob-" + uuid.uuid4().hex)  # fmt: skip


def add(index, ws, path, text, vector=None):
    r = rec(path, len(text))
    index.put_file(ws, r)
    vectors = None if vector is None else np.asarray([vector], dtype=np.float32)
    assert index.set_content(ws, path, r.version, text=text, chunks=[Chunk(0, 1, 1, text, "")],
                             vectors=vectors, embedder=EMB, kind="text", status=READY)  # fmt: skip
    return r


def in_threads(n: int, fn) -> list:
    """Run `fn(i)` in n threads that all start at the same moment."""
    barrier = threading.Barrier(n)

    def run(i):
        barrier.wait()
        return fn(i)

    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(run, range(n)))


def paths(hits) -> list[str]:
    return [h.path for h in hits]


# ---------------------------------------------------------------- replicas
def test_replicas_see_each_others_writes(index, ws):
    other = open_index(URL)
    try:
        add(index, ws, "/a.md", "needle one", [1, 0, 0, 0])
        assert other.get_text(ws, "/a.md") == "needle one"
        assert paths(other.search_keyword(ws, "needle", PathFilter(), 5)) == ["/a.md"]
        assert paths(other.search_vector(ws, np.array([1, 0, 0, 0], "f4"), EMB, PathFilter(), 5)) == [
            "/a.md"]  # fmt: skip
        other.move_file(ws, "/a.md", "/b.md")
        assert index.get_file(ws, "/a.md") is None
        assert [p for p, _ in index.iter_text(ws, PathFilter(), ["needle"])] == ["/b.md"]
        assert other.delete_file(ws, "/b.md") is not None
        assert index.search_vector(ws, np.array([1, 0, 0, 0], "f4"), EMB, PathFilter(), 5) == []
    finally:
        other.close()


def test_schema_creation_is_idempotent_and_race_safe(index):
    """Replicas starting at once on an empty schema all come up; the schema is created once."""
    import psycopg

    schema = "race_" + uuid.uuid4().hex[:12]
    url = f"{URL}{'&' if '?' in URL else '?'}options=-csearch_path%3D{schema},public"
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
        try:
            replicas = in_threads(6, lambda i: open_index(url))
            try:
                for i, replica in enumerate(replicas):
                    add(replica, "w", f"/{i}.md", f"written by replica {i}")
                assert len(replicas[0].list_files("w", PathFilter())) == 6
                assert len(replicas[0].search_keyword("w", "replica", PathFilter(), 10)) == 6
            finally:
                for replica in replicas:
                    replica.close()
            open_index(url).close()  # opening an existing schema changes nothing
            tables = conn.execute(
                "SELECT count(*) FROM pg_tables WHERE schemaname = %s", (schema,)
            ).fetchone()[0]
            assert tables == 5
            assert index.list_files("w", PathFilter()) == []  # nothing leaked into `public`
        finally:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


# ---------------------------------------------------------------- concurrency
def test_concurrent_writers_of_one_path(index, ws):
    def write(i):
        r = rec("/same.md")
        old = index.put_file(ws, r)
        chunks = [Chunk(j, j + 1, j + 1, f"writer{i} line{j}", "") for j in range(i + 1)]
        text = "\n".join(c.text for c in chunks)
        applied = index.set_content(ws, "/same.md", r.version, text=text, chunks=chunks,
                                    vectors=np.eye(4, dtype="f4")[[0] * len(chunks)],
                                    embedder=EMB, kind="text", status=READY)  # fmt: skip
        return r, old, applied, text

    n = 8
    results = in_threads(n, write)
    assert sorted(r.version for r, _, _, _ in results) == list(range(1, n + 1))
    # Every writer but the first replaced exactly one predecessor: no blob is leaked.
    olds = [old.blob_key for _, old, _, _ in results if old is not None]
    assert len(olds) == n - 1 and len(set(olds)) == n - 1
    last, _, applied, text = max(results, key=lambda t: t[0].version)
    assert applied
    got = index.get_file(ws, "/same.md")
    assert (got.version, got.blob_key, got.status) == (n, last.blob_key, READY)
    assert index.get_text(ws, "/same.md") == text
    assert got.chunks == len(index.get_chunks(ws, "/same.md")) == text.count("\n") + 1
    assert index.stats(ws)["embedded_chunks"] == got.chunks
    assert len(index.list_files(ws, PathFilter())) == 1


def test_concurrent_moves_to_one_destination(index, ws):
    n = 6
    for i in range(n):
        add(index, ws, f"/src{i}.md", f"file {i}")

    def move(i):
        try:
            return index.move_file(ws, f"/src{i}.md", "/dst.md").path
        except Conflict:
            return None

    assert sorted(filter(None, in_threads(n, move))) == ["/dst.md"]
    assert len(index.list_files(ws, PathFilter())) == n
    assert paths(index.search_keyword(ws, "dst", PathFilter(), 10)) == ["/dst.md"]


def test_opposite_moves_do_not_deadlock(index, ws):
    add(index, ws, "/a.md", "a")
    add(index, ws, "/b.md", "b")

    def move(i):
        src, dst = ("/a.md", "/b.md") if i % 2 else ("/b.md", "/a.md")
        for _ in range(20):
            with pytest.raises(Conflict):
                index.move_file(ws, src, dst)

    in_threads(4, move)
    assert paths(index.list_files(ws, PathFilter())) == ["/a.md", "/b.md"]


# ---------------------------------------------------------------- grep feed
def test_iter_text_holds_no_connection_between_yields(ws):
    index = open_index(URL)
    index.close()
    from agentdocs.index.postgres import PostgresIndex

    index = PostgresIndex(URL, pool_size=1)
    try:
        for name in "abc":
            add(index, ws, f"/{name}.txt", f"needle {name}")
        for literals in (None, ["needle"]):
            it = index.iter_text(ws, PathFilter(), literals)
            assert next(it) == ("/a.txt", "needle a")
            # The only pooled connection is free while the generator is suspended...
            assert index.get_file(ws, "/b.txt") is not None
            add(index, ws, "/d.txt", "needle d")  # ...and writers are not blocked.
            it.close()
            assert index.delete_file(ws, "/d.txt") is not None
    finally:
        index.close()


def test_iter_text_pages_and_falls_back_when_a_literal_is_common(index, ws, monkeypatch):
    monkeypatch.setattr("agentdocs.index.postgres._PAGE", 3)
    monkeypatch.setattr("agentdocs.index.postgres._BATCH_FILES", 2)
    expected = [f"/f{i:02d}.txt" for i in range(11)]
    for p in reversed(expected):
        add(index, ws, p, f"common{ws} in {p}")
    index.put_file(ws, rec("/f05.bin"))  # no text: never yielded
    assert [p for p, _ in index.iter_text(ws, PathFilter(), None)] == expected
    # More files contain the literal than the index is asked for: every file is fed.
    assert [p for p, _ in index.iter_text(ws, PathFilter(), [f"common{ws}"])] == expected
    assert dict(index.iter_text(ws, PathFilter(), [f"{ws} in /f07"])) == {
        "/f07.txt": f"common{ws} in /f07.txt"}  # fmt: skip
    assert [p for p, _ in index.iter_text(ws, PathFilter(prefix="/f1"), None)] == ["/f10.txt"]


def test_iter_text_prefilter_is_safe_for_non_ascii_and_wildcards(index, ws):
    add(index, ws, "/upper.txt", "LE CAFÉ EST OUVERT")
    add(index, ws, "/ko.txt", "문서 검색을 지원합니다")
    add(index, ws, "/like.txt", r"100% sure, snake_case and back\slash")
    add(index, ws, "/other.txt", "100 percent sure, snakeXcase and backslash")

    def got(*literals):
        return [p for p, _ in index.iter_text(ws, PathFilter(), list(literals))]

    assert "/upper.txt" in got("café est")  # must hold whatever the database locale folds
    assert "/ko.txt" in got("검색을")  # (not narrowed down if the locale is plain "C")
    assert got("100% sure") == ["/like.txt"]
    assert got("snake_case") == ["/like.txt"]
    assert got(r"back\slash") == ["/like.txt"]


# ---------------------------------------------------------------- paths
def test_prefix_scans_compare_bytewise(index, ws):
    names = ["/d/a.md", "/d/Z.md", "/d/é.md", "/d/한글.md", "/d/\U0001f600.md", "/d/\U0010fffd.md",
             "/D/a.md", "/d!/a.md", "/dz/a.md", "/d.md"]  # fmt: skip
    for p in names:
        add(index, ws, p, "x")
    under = [f.path for f in index.list_files(ws, PathFilter(prefix="/d/"))]
    assert under == sorted(p for p in names if p.startswith("/d/"))
    assert [e.name for e in index.list_dir(ws, "/d/")] == sorted(p[3:] for p in under)
    # Directories sort as `name/`, exactly as in the SQLite backend.
    assert [e.name for e in index.list_dir(ws, "/")] == ["D", "d!", "d.md", "d", "dz"]


# ---------------------------------------------------------------- keyword
def test_keyword_rare_terms_outrank_common_ones(index, ws):
    for i in range(8):
        add(index, ws, f"/common{i}.md", "deploy the service. " * 6)
    add(index, ws, "/rare.md", "how we deploy with kubernetes")
    hits = index.search_keyword(ws, "kubernetes service deploy", PathFilter(), 20)
    assert len(hits) == 9 and hits[0].path == "/rare.md"
    assert all(h.score > 0 for h in hits)


def test_keyword_stop_words_tokens_and_phrases(index, ws):
    add(index, ws, "/hamlet.md", "To be, or not to be, that is the question")
    add(index, ws, "/code.md", "see retry_client.py and docs/setup-guide.md at v1.2.3")
    add(index, ws, "/who.md", "the who played a concert")
    q = lambda query: paths(index.search_keyword(ws, query, PathFilter(), 10))  # noqa: E731
    # Stop words are ignored next to real terms, and used when there is nothing else.
    assert q("the concert") == ["/who.md"]
    assert set(q("the who")) == {"/hamlet.md", "/who.md"}
    assert q('"to be or not to be"') == ["/hamlet.md"]
    assert q('"be to"') == []
    # Punctuation always separates tokens (no "file name" or "version" tokens).
    for query in ("retry", "client", "setup", "guide", "retry_client", '"v1 2 3"'):
        assert q(query) == ["/code.md"], query


def test_keyword_hostile_and_odd_queries_never_raise(index, ws):
    add(index, ws, "/a.md", "plain text")
    for query in ["'", "''", "\\", "a\\'b", "%s %(x)s", "a:*", "!a & | b", "<->", "\x00x", "²³",
                  "_ __ _a_", "ǅ İ ı ſ ß", "\U0001f600 ́ ‍", "x" * 5000, '"ǅ ́"',
                  " ".join(f"w{i}" for i in range(200))]:  # fmt: skip
        index.search_keyword(ws, query, PathFilter(), 5)


def test_nul_characters_are_dropped(index, ws):
    r = rec("/nul.txt")
    index.put_file(ws, r)
    assert index.set_content(ws, "/nul.txt", r.version, text="a\x00b\nc",
                             chunks=[Chunk(0, 1, 2, "a\x00b\nc", "h\x00")], vectors=None,
                             embedder=None, kind="text", status=READY, error="e\x00")  # fmt: skip
    assert index.get_text(ws, "/nul.txt") == "ab\nc"
    assert index.get_file(ws, "/nul.txt").lines == 2
