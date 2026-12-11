from __future__ import annotations

import pytest

from agentdocs.embeddings import Embedder
from agentdocs.errors import InvalidRequest


def test_hybrid_finds_by_meaning_without_shared_words(corpus):
    # "reimbursement" never appears in the corpus; the refund section is about it.
    res = corpus.search("reimbursement")
    assert res.mode == "hybrid" and res.note is None
    top = res.hits[0]
    assert top.path == "/handbook/payments.md" and top.semantic_rank == 1
    assert top.keyword_rank is None
    assert "money back" in top.text


def test_hybrid_ranks_passages_matched_by_both_retrievers_first(corpus):
    res = corpus.search("retry backoff")
    top = res.hits[0]
    assert top.keyword_rank is not None and top.semantic_rank is not None
    assert top.path in ("/handbook/reliability.md", "/src/retry_client.py")
    assert top.score > res.hits[-1].score
    assert all(0 < h.score <= 1 for h in res.hits)
    assert res.hits == sorted(res.hits, key=lambda h: -h.score)


def test_modes(corpus):
    kw = corpus.search("ORD-1042", mode="keyword")
    assert kw.mode == "keyword" and kw.hits[0].path == "/handbook/payments.md"
    assert all(h.semantic_rank is None for h in kw.hits)
    sem = corpus.search("feline", mode="semantic")
    assert sem.mode == "semantic" and sem.hits[0].path == "/notes/pets.txt"
    assert all(h.keyword_rank is None for h in sem.hits)
    with pytest.raises(InvalidRequest):
        corpus.search("x", mode="fuzzy")
    with pytest.raises(InvalidRequest):
        corpus.search("   ")


def test_semantic_tail_of_unrelated_passages_is_dropped(corpus):
    hits = corpus.search("feline", mode="semantic").hits
    assert [h.path for h in hits] == ["/notes/pets.txt"]


def test_hit_points_at_exact_lines_and_heading(corpus):
    hit = corpus.search("refund policy", mode="keyword").hits[0]
    lines = corpus.read(hit.path, hit.start_line, hit.end_line - hit.start_line + 1).lines
    assert "\n".join(lines) == hit.text
    assert hit.heading.startswith("Payments")
    public = hit.public()
    assert public["lines"] == [hit.start_line, hit.end_line] and public["matched"] == ["keyword"]


def test_scope_by_directory_file_and_glob(corpus):
    assert {h.path for h in corpus.search("retry", path="/src").hits} == {"/src/retry_client.py"}
    only = corpus.search("retry", path="/handbook/reliability.md").hits
    assert {h.path for h in only} == {"/handbook/reliability.md"}
    assert {h.path for h in corpus.search("retry", glob="*.py").hits} == {"/src/retry_client.py"}
    assert corpus.search("retry", path="/notes", mode="keyword").hits == []


def test_limit_and_per_file_cap(drive):
    body = "\n\n".join(f"Paragraph {i} about invoices and billing. " * 12 for i in range(30))
    drive.write("/long.md", body)
    drive.write("/short.md", "One line about invoices.")
    hits = drive.search("invoices", limit=10).hits
    assert sum(h.path == "/long.md" for h in hits) == 3  # diversity cap
    assert "/short.md" in {h.path for h in hits}
    assert len(drive.search("invoices", limit=1).hits) == 1
    assert sum(h.path == "/long.md" for h in drive.search("invoices", max_per_file=5).hits) == 5


def test_falls_back_to_keyword_when_the_embedder_is_down(corpus):
    class Down(Embedder):
        id = "concept:test"

        def embed_documents(self, texts):
            raise RuntimeError("model server unreachable")

    corpus.engine.embedder = Down()
    res = corpus.search("refund")
    assert res.mode == "keyword" and "model server unreachable" in res.note
    assert res.hits[0].path == "/handbook/payments.md"
    sem = corpus.search("refund", mode="semantic")
    assert sem.hits == [] and "unavailable" in sem.note
    # Writes keep working (keyword-only) while the embedder is down...
    corpus.write("/new.md", "fresh invoice text")
    assert corpus.search("fresh", mode="keyword").hits[0].path == "/new.md"
    assert corpus.stat("/new.md").embedder is None


def test_keyword_only_engine(tmp_path):
    from agentdocs.service import Engine
    from helpers import make_settings

    with Engine(make_settings(tmp_path, embeddings="none")) as engine:
        assert engine.embedder is None
        d = engine.drive()
        d.write("/a.md", "alpha beta")
        res = d.search("alpha")
        assert res.mode == "keyword" and res.hits[0].path == "/a.md"
        assert d.stats()["embeddings"] is None and d.stats()["embedded_chunks"] == 0


def test_hybrid_score_reflects_how_many_retrievers_agreed(corpus):
    # Found by meaning only: half of the best possible score, never "1.00".
    only_semantic = corpus.search("reimbursement").hits[0]
    assert only_semantic.keyword_rank is None and only_semantic.score == pytest.approx(0.5)
    both = corpus.search("retry backoff").hits[0]
    assert both.score > 0.5
    # A single-retriever mode is scored against itself.
    assert corpus.search("feline", mode="semantic").hits[0].score == pytest.approx(1.0)


def test_weak_semantic_matches_are_dropped(tmp_path):
    from agentdocs.service import Engine
    from helpers import ConceptEmbedder, make_settings

    def top(min_similarity):
        settings = make_settings(tmp_path / str(min_similarity), min_similarity=min_similarity)
        with Engine(settings, embedder=ConceptEmbedder()) as engine:
            drive = engine.drive()
            drive.write("/pets.txt", "My cat sleeps all day and the dog chases refunds.\n")
            return drive.search("feline", mode="semantic").hits

    assert top(0.0) and not top(0.999)


def test_a_failing_embedder_is_not_retried_on_every_query(corpus, monkeypatch):
    calls = []

    class Down(Embedder):
        id = corpus.engine.embedder.id

        def embed_documents(self, texts):
            raise RuntimeError("down")

        def embed_query(self, text):
            calls.append(text)
            raise RuntimeError("connection refused")

    monkeypatch.setattr(corpus.engine, "embedder", Down())
    for _ in range(3):
        res = corpus.search("refund")
        assert res.mode == "keyword" and "connection refused" in res.note and res.hits
    assert len(calls) == 1  # the next attempts wait for the retry window
    corpus.engine._embed_down_until = 0
    corpus.search("refund")
    assert len(calls) == 2


def test_files_uploaded_during_an_embedder_outage_are_embedded_afterwards(drive):
    import time

    engine, real = drive.engine, drive.engine.embedder

    class Flaky(Embedder):
        id, down = real.id, True

        def embed_documents(self, texts):
            if self.down:
                raise RuntimeError("down")
            return real.embed_documents(texts)

        def embed_query(self, text):
            return self.embed_documents([text])[0]

    engine.embedder = flaky = Flaky()
    drive.write("/a.txt", "My cat sleeps all day.\n")
    drive.write("/b.txt", "The kitten plays.\n")  # inside the retry window: not even tried
    assert drive.stats()["embedded_chunks"] == 0 and drive.stat("/a.txt").status == "ready"
    flaky.down = False
    engine._embed_down_until = 0
    drive.search("feline")  # the first query that gets through triggers the catch-up
    deadline = time.time() + 10
    while drive.stats()["embedded_chunks"] < 2 and time.time() < deadline:
        time.sleep(0.02)
    assert {h.path for h in drive.search("feline", mode="semantic").hits} == {"/a.txt", "/b.txt"}
