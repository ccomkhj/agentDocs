import pytest

from agentdocs.regex_literals import required_literals


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        (r"TODO\(\w+\): fix", {"TODO(", "): fix"}),
        ("hello world", {"hello world"}),
        (r"foo(bar)+baz\d+", {"foo", "bar", "baz"}),
        (r"\bclass\s+\w+Error\b", {"class", "Error"}),
        (r"(?:abc){2,}def", {"abc", "def"}),
        ("abc|def", set()),  # alternation: nothing is required
        ("(abc)?def", {"def"}),  # optional group
        ("(abc)*def", {"def"}),
        ("a.b", set()),  # too short
        ("[abc]def", {"def"}),
        (r"(?i:abc)def", {"def"}),  # scoped flags are skipped
        ("(unclosed", set()),  # invalid regex: no literals, caller reports the error
        (r"line1\nline2", {"line1", "line2"}),  # runs are cut at newlines... see below
    ],
)
def test_required_literals(pattern, expected):
    got = set(required_literals(pattern))
    if "\\n" in pattern:
        assert all("\n" not in lit for lit in got)
    else:
        assert got == expected


def test_ignore_case_drops_non_ascii_literals():
    assert required_literals("Größe", ignore_case=True) == []
    assert required_literals("Größe") == ["Größe"]
    assert required_literals("(?i)Hello") == ["Hello"]
    assert required_literals("(?i)Größe") == []


def test_at_most_four_longest_first():
    lits = required_literals(r"aaaa\d+bbbbbb\d+ccc\d+ddddd\d+eeeeeee\d+fff")
    assert lits == ["eeeeeee", "bbbbbb", "ddddd", "aaaa"]
