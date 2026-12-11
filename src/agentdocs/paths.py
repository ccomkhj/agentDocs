"""Virtual path handling. Paths are absolute, POSIX style, case sensitive.

Directories are implicit (as in S3): a directory exists while a file lives under it.
"""

from __future__ import annotations

import re
import unicodedata

from .errors import InvalidPath, InvalidRequest
from .models import PathFilter

MAX_PATH = 1024
GLOB_CHARS = re.compile(r"[*?\[]")
# Bidirectional overrides and the code points range scans use as a sentinel.
_FORBIDDEN = set("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\ufffe\uffff\U0010ffff")


def normalize(path: str) -> str:
    """Return the canonical form of a file path: `/a/b.txt`."""
    if not isinstance(path, str) or not path.strip():
        raise InvalidPath("path must be a non-empty string")
    # Control characters would let a file name rewrite a terminal or an agent's
    # context; lone surrogates (undecodable file names) cannot be stored.
    if any(c in _FORBIDDEN or unicodedata.category(c) in ("Cc", "Cs") for c in path):
        raise InvalidPath("path contains control or unencodable characters")
    parts: list[str] = []
    for part in path.replace("\\", "/").split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise InvalidPath("'..' is not allowed in paths")
        parts.append(part)
    if not parts:
        raise InvalidPath("path must name a file, not the root")
    out = "/" + "/".join(parts)
    if len(out) > MAX_PATH:
        raise InvalidPath(f"path longer than {MAX_PATH} characters")
    return out


def normalize_dir(path: str | None) -> str:
    """Return a directory prefix that always ends with `/` (`/` is the root)."""
    if path is None or path.strip() in ("", "/", "."):
        return "/"
    return normalize(path) + "/"


def basename(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def prefix_upper_bound(prefix: str) -> str:
    """Smallest string greater than every string starting with `prefix`."""
    return prefix + "\U0010ffff"


def glob_to_regex(pattern: str) -> str:
    """Translate a glob to an anchored regex (valid for Python `re` and PostgreSQL).

    `*` and `?` stay inside one path segment, `**` crosses segments, `[abc]` and
    `{a,b}` work as in a shell.
    """
    if len(pattern) > MAX_PATH:
        raise InvalidRequest(f"glob longer than {MAX_PATH} characters")
    i, n, out, depth = 0, len(pattern), [], 0
    while i < n:
        c = pattern[i]
        if c == "*" and pattern[i : i + 2] == "**":
            i += 2
            while pattern[i : i + 1] == "*":
                i += 1
            if pattern[i : i + 1] == "/":  # `**/` also matches zero directories
                i += 1
                out.append("(?:.*/)?")
            else:
                out.append(".*")
            continue
        if c in "*?":
            # A run such as `*?*?` is "at least two characters": one quantifier
            # instead of several that would backtrack against each other.
            j = i
            while j < n and pattern[j] in "*?" and pattern[j : j + 2] != "**":
                j += 1
            run = pattern[i:j]
            least = run.count("?")
            if "*" not in run:
                out.append("[^/]" if least == 1 else f"[^/]{{{least}}}")
            else:
                out.append("[^/]*" if not least else f"[^/]{{{least},}}")
            i = j
            continue
        if c == "[":
            j = pattern.find("]", i + 2)
            if j == -1:
                out.append(r"\[")
            else:
                body = pattern[i + 1 : j].replace("\\", "\\\\")
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append(f"[{body}]")
                i = j
        elif c == "{" and "}" in pattern[i:]:
            depth += 1
            out.append("(?:")
        elif c == "}" and depth:
            depth -= 1
            out.append(")")
        elif c == "," and depth:
            out.append("|")
        else:
            out.append(re.escape(c))
        i += 1
    result = "^" + "".join(out) + "$"
    try:
        re.compile(result)
    except re.error:
        raise InvalidRequest(f"invalid glob pattern: {pattern}") from None
    return result


def path_filter(path: str | None = None, glob: str | None = None) -> PathFilter:
    """Build a filter from a directory `path` (taken literally) and/or a `glob`.

    A relative glob (`*.pdf`, `notes/**`) matches at any depth under `path`, like
    ripgrep's `--glob`; a glob starting with `/` is anchored at the root.
    """
    prefix = normalize_dir(path)
    regex = None
    if glob:
        glob = glob.strip().replace("\\", "/")
        if glob.startswith("/"):
            regex = glob_to_regex(glob)
            static = GLOB_CHARS.split(glob, maxsplit=1)[0].split("{", 1)[0]
            static = static[: static.rfind("/") + 1]
            if static.startswith(prefix):
                prefix = static
        else:
            body = glob_to_regex(glob)[1:-1]
            if not body.startswith("(?:.*/)?"):  # `**/x` already matches at any depth
                body = "(?:.*/)?" + body
            regex = "^" + re.escape(prefix) + body + "$"
    return PathFilter(prefix=prefix, regex=regex)
