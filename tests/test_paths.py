import re

import pytest

from agentdocs import paths
from agentdocs.errors import InvalidPath


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a.txt", "/a.txt"),
        ("/a//b/./c.md", "/a/b/c.md"),
        ("\\win\\style.doc", "/win/style.doc"),
        ("/trailing/slash/", "/trailing/slash"),
        ("/유니코드/파일.md", "/유니코드/파일.md"),
    ],
)
def test_normalize(raw, expected):
    assert paths.normalize(raw) == expected


@pytest.mark.parametrize("bad", ["", "  ", "/", "../etc/passwd", "/a/../b", "a\x00b", "a\nb"])
def test_normalize_rejects(bad):
    with pytest.raises(InvalidPath):
        paths.normalize(bad)


def test_normalize_dir():
    assert paths.normalize_dir(None) == "/"
    assert paths.normalize_dir("/") == "/"
    assert paths.normalize_dir("docs") == "/docs/"
    assert paths.normalize_dir("/docs/") == "/docs/"


@pytest.mark.parametrize(
    ("glob", "matches", "rejects"),
    [
        ("*.md", ["a.md"], ["a.txt", "d/a.md"]),
        ("**/*.md", ["a.md", "d/a.md", "d/e/a.md"], ["a.txt"]),
        ("docs/**", ["docs/a", "docs/b/c"], ["doc/a"]),
        ("report-202?.pdf", ["report-2024.pdf"], ["report-20245.pdf"]),
        ("*.{md,txt}", ["a.md", "a.txt"], ["a.pdf"]),
        ("[a-c]x.py", ["ax.py", "cx.py"], ["dx.py"]),
        ("[!a]x.py", ["bx.py"], ["ax.py"]),
        ("a+b (1).txt", ["a+b (1).txt"], ["aab (1).txt"]),
    ],
)
def test_glob_to_regex(glob, matches, rejects):
    rx = re.compile(paths.glob_to_regex(glob))
    for m in matches:
        assert rx.search(m), (glob, m)
    for r in rejects:
        assert not rx.search(r), (glob, r)


def test_path_filter_relative_glob_matches_any_depth():
    flt = paths.path_filter("/docs", "*.pdf")
    assert flt.prefix == "/docs/"
    rx = re.compile(flt.regex)
    assert rx.search("/docs/a.pdf") and rx.search("/docs/x/y/a.pdf")
    assert not rx.search("/other/a.pdf") and not rx.search("/docs/a.pdf.txt")


def test_path_filter_absolute_glob_narrows_prefix():
    flt = paths.path_filter(None, "/reports/2024/*.md")
    assert flt.prefix == "/reports/2024/"
    assert re.search(flt.regex, "/reports/2024/q1.md")
    assert not re.search(flt.regex, "/reports/2024/deep/q1.md")


def test_path_filter_accepts_glob_as_path():
    flt = paths.path_filter("/docs/**/*.md")
    assert flt.prefix == "/docs/"
    assert re.search(flt.regex, "/docs/a/b.md")
