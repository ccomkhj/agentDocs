from __future__ import annotations

import random
import re

import pytest

from agentdocs.errors import InvalidRequest
from agentdocs.models import PathFilter


def test_basic_match_with_line_numbers(corpus):
    res = corpus.grep(r"TODO\(\w+\): fix")
    assert [(m.path, m.line, m.text) for m in res.matches] == [
        ("/handbook/reliability.md", 4, "TODO(alice): fix flaky test in retry_client.py")]  # fmt: skip
    assert res.counts == {"/handbook/reliability.md": 1}
    assert res.indexed and not res.truncated


def test_context_lines(corpus):
    (m,) = corpus.grep("class RetryError", context=2).matches
    assert m.line == 4 and m.before == ["", ""] and m.after == ["    pass", ""]


def test_ignore_case_and_inline_flags(corpus):
    assert not corpus.grep("retryerror").counts
    assert corpus.grep("retryerror", ignore_case=True).counts == {"/src/retry_client.py": 2}
    assert corpus.grep("(?i)retryerror").counts == {"/src/retry_client.py": 2}


def test_anchors_apply_per_line(corpus):
    assert corpus.grep(r"^import time$").counts == {"/src/retry_client.py": 1}
    assert corpus.grep(r"^Max attempts: \d+$").counts == {"/handbook/reliability.md": 1}
    assert not corpus.grep(r"^attempts").counts


def test_scope(corpus):
    assert set(corpus.grep("retry", ignore_case=True).counts) == {
        "/handbook/reliability.md", "/src/retry_client.py"}  # fmt: skip
    assert set(corpus.grep("retry", glob="*.py").counts) == {"/src/retry_client.py"}
    assert set(corpus.grep("retry", path="/handbook").counts) == {"/handbook/reliability.md"}
    assert set(corpus.grep("retry", path="/src/retry_client.py").counts) == {
        "/src/retry_client.py"}  # fmt: skip
    assert not corpus.grep("retry", path="/notes").counts


def test_files_only_and_limits(drive):
    for i in range(10):
        drive.write(f"/logs/{i}.log", "\n".join(["ERROR disk full"] * 5))
    res = drive.grep("ERROR", files_only=True)
    assert len(res.counts) == 10 and res.matches == []
    res = drive.grep("ERROR", files_only=True, limit=3)
    assert len(res.counts) == 3 and res.truncated
    res = drive.grep("ERROR", limit=7)
    assert len(res.matches) == 7 and res.truncated
    assert [m.path for m in res.matches[:5]] == ["/logs/0.log"] * 5  # path order


def test_invalid_and_empty_patterns(corpus):
    with pytest.raises(InvalidRequest, match="invalid regex"):
        corpus.grep("(unclosed")
    with pytest.raises(InvalidRequest):
        corpus.grep("")


def test_patterns_without_literals_fall_back_to_a_full_scan(corpus):
    res = corpus.grep(r"\d{4}")
    assert res.indexed is False
    assert res.counts == {"/handbook/payments.md": 1}
    assert res.files_scanned == 5  # every text file


def test_index_prefilter_skips_files(corpus):
    res = corpus.grep("exponential backoff")
    assert res.indexed and res.files_scanned == 1


def test_long_lines_are_clipped_around_the_match(drive):
    drive.write("/min.js", "a" * 3000 + "NEEDLE" + "b" * 3000)
    (m,) = drive.grep("NEEDLE").matches
    assert "NEEDLE" in m.text and len(m.text) < 600


def test_catastrophic_regex_is_cut_off(drive):
    drive.write("/evil.txt", "a" * 40 + "!")
    res = drive.grep(r"(a|aa)+$", timeout=0.3)
    assert res.truncated and not res.counts


def test_lookaround_and_text_anchors(drive):
    drive.write("/t.txt", "foo\nbar foo\nfoo bar\n")
    assert [m.line for m in drive.grep(r"(?<!bar )foo").matches] == [1, 3]
    assert [m.line for m in drive.grep(r"\Afoo").matches] == [1, 3]
    assert [m.line for m in drive.grep(r"foo\Z").matches] == [1, 2]


def test_prefilter_agrees_with_brute_force(drive):
    """The trigram prefilter may only ever skip files that cannot match."""
    rng = random.Random(7)
    words = ["alpha", "Beta", "gamma_ray", "delta-9", "TODO(bob)", "100%", "naïve", "über",
             "my_var", "x", "é", "FooBar", "foo.bar", "end$", "tab\there"]  # fmt: skip
    texts = {}
    for i in range(60):
        lines = [
            " ".join(rng.choices(words, k=rng.randint(1, 6))) for _ in range(rng.randint(1, 8))
        ]
        texts[f"/f{i:02}.txt"] = "\n".join(lines)
        drive.write(f"/f{i:02}.txt", texts[f"/f{i:02}.txt"])
    patterns = [
        "alpha", "Beta", "beta", r"gamma_ray", r"delta-\d", r"TODO\(\w+\)", "100%", "naïve",
        "NAÏVE", "über", r"my_var\s", r"foo\.bar", r"FooBar|alpha", r"(alpha|Beta) gamma",
        r"end\$", r"tab\there", r"\bx\b", "é", r"a.pha", "(?i)foobar", r"alpha.*Beta",
        r"[Bb]eta\s+gamma_ray", "ray delta",
    ]  # fmt: skip
    for pattern in patterns:
        for ignore_case in (False, True):
            rx = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
            expected = {
                path: n
                for path, text in texts.items()
                if (n := sum(1 for line in text.split("\n") if rx.search(line)))
            }
            got = drive.grep(pattern, ignore_case=ignore_case, limit=5000).counts
            assert got == expected, (pattern, ignore_case)


def test_iter_text_like_wildcards_are_not_trusted(drive):
    # `_` and `%` in a literal must not turn into LIKE wildcards that hide files.
    drive.write("/a.txt", "value_100%_done")
    drive.write("/b.txt", "valueX100YYdone")
    assert drive.grep(r"value_100%_done").counts == {"/a.txt": 1}
    got = [p for p, _ in drive.engine.index.iter_text("default", PathFilter(), ["value_100%_done"])]
    assert "/a.txt" in got


def test_case_insensitive_matches_beyond_ascii_are_not_lost(drive):
    drive.write("/plain.txt", "top secret\n")
    drive.write("/long-s.txt", "top \u017fecret\n")  # LATIN SMALL LETTER LONG S
    drive.write("/kelvin.txt", "300 \u212aelvin\n")  # KELVIN SIGN
    drive.write("/other.txt", "nothing\n")
    res = drive.grep("secret", ignore_case=True)
    assert sorted(res.counts) == ["/long-s.txt", "/plain.txt"] and res.indexed
    assert res.files_scanned == 3  # the two candidates plus the other odd-case file
    assert list(drive.grep("(?i)kelvin").counts) == ["/kelvin.txt"]
    assert list(drive.grep("secret").counts) == ["/plain.txt"]


@pytest.mark.parametrize(
    ("pattern", "text", "lines"),
    [
        (r"^[^a]*+$", "ccb\nxa\n", [1]),  # possessive: must not run across lines
        (r"^(?>[^a]*)$", "ccb\nxa\n", [1]),
        (r"(?-m:^)foo", "line1\nfoo\n", [2]),  # every line is its own text
        (r"[[:alpha:]]abc", "xabc\n", [1]),  # POSIX class, not the literal "]abc"
        (r"(?:hunter){e<=1}", "the huntr2 password\n", [1]),  # fuzzy match
        (r"sec[rx]et\{", "a secret{ here\n", [1]),
    ],
)
def test_engine_specific_syntax_is_matched_exactly(drive, pattern, text, lines):
    drive.write("/t.txt", text)
    drive.write("/noise.txt", "unrelated\n")
    assert [m.line for m in drive.grep(pattern).matches if m.path == "/t.txt"] == lines


@pytest.mark.parametrize(
    "pattern",
    ["a{5000000}", "(?:a{1000}){1000}", "(" * 3000 + ")" * 3000, "(?R)", "(a|(?1))*$", "x" * 3000],
)
def test_expensive_patterns_are_refused_up_front(drive, pattern):
    drive.write("/a.txt", "aaaa\n")
    with pytest.raises(InvalidRequest):
        drive.grep(pattern)
