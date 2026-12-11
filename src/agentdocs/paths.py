"""Virtual path handling. Paths are absolute, POSIX style, case sensitive.

Directories are implicit (as in S3): a directory exists while a file lives under it.
"""

from __future__ import annotations

import re

from .errors import InvalidPath
from .models import PathFilter

MAX_PATH = 1024
_GLOB_CHARS = re.compile(r"[*?\[]")


def normalize(path: str) -> str:
    """Return the canonical form of a file path: `/a/b.txt`."""
    if not isinstance(path, str) or not path.strip():
        raise InvalidPath("path must be a non-empty string")
    if "\x00" in path or "\n" in path or "\r" in path:
        raise InvalidPath("path contains control characters")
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
    i, n, out, depth = 0, len(pattern), [], 0
    while i < n:
        c = pattern[i]
        if c == "*":
            if pattern[i : i + 2] == "**":
                i += 2
                if pattern[i : i + 1] == "/":  # `**/` also matches zero directories
                    i += 1
                    out.append("(?:.*/)?")
                else:
                    out.append(".*")
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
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
    return "^" + "".join(out) + "$"


def path_filter(path: str | None = None, glob: str | None = None) -> PathFilter:
    """Build a filter from a directory/file `path` and/or a `glob`.

    A relative glob (`*.pdf`, `notes/**`) matches at any depth under `path`, like
    ripgrep's `--glob`; a glob starting with `/` is anchored at the root.
    """
    path = (path or "/").strip() or "/"
    if _GLOB_CHARS.search(path):  # tolerate a glob passed as the path
        glob, path = (path if glob is None else glob), "/"
    prefix = normalize_dir(path)
    regex = None
    if glob:
        glob = glob.strip().replace("\\", "/")
        if glob.startswith("/"):
            regex = glob_to_regex(glob)
            static = _GLOB_CHARS.split(glob, maxsplit=1)[0].split("{", 1)[0]
            static = static[: static.rfind("/") + 1]
            if static.startswith(prefix):
                prefix = static
        else:
            body = glob_to_regex(glob)[1:-1]
            regex = "^" + re.escape(prefix) + "(?:.*/)?" + body + "$"
    return PathFilter(prefix=prefix, regex=regex)


def file_or_dir_filter(path: str | None, glob: str | None = None) -> tuple[PathFilter, str | None]:
    """Like `path_filter`, also returning the exact file path `path` may name.

    The caller checks whether that file exists; if so the search is scoped to it.
    """
    flt = path_filter(path, glob)
    exact = None
    if path and not _GLOB_CHARS.search(path) and path.strip() not in ("", "/", "."):
        exact = normalize(path)
    return flt, exact
