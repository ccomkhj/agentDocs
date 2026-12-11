"""Find substrings every match of a regex must contain.

`grep` over a whole drive would have to scan every byte. Instead we extract the
literal runs a pattern requires (`TODO\\(\\w+\\): fix` -> ["TODO(", "): fix"]) and
ask a trigram index for the files containing all of them; only those are
scanned. Extraction is conservative: when in doubt it returns nothing and the
caller falls back to a full scan.
"""

from __future__ import annotations

import re

try:  # Python 3.11+
    from re import _constants as _c
    from re import _parser as _p
except ImportError:  # pragma: no cover - Python 3.10
    import sre_constants as _c
    import sre_parse as _p

MIN_LITERAL = 3  # a trigram index cannot serve anything shorter


# Syntax the `regex` engine gives a meaning that Python's `re` parser, used
# here, reads as plain characters: POSIX classes (`[[:alpha:]]`) and fuzzy
# matching (`(?:foo){e<=1}`). `{` counts only when it is not a counted repeat.
_FOREIGN = re.compile(r"\[:|(?<!\\)(?:\\\\)*\{(?!\d+(?:,\d*)?\}|,\d+\})")


def required_literals(pattern: str, ignore_case: bool = False) -> list[str]:
    """Return literals (len >= 3) that must appear, on one line, in any match."""
    if _FOREIGN.search(pattern):
        return []
    try:
        parsed = _p.parse(pattern, re.IGNORECASE if ignore_case else 0)
    except Exception:
        return []
    flags = parsed.state.flags
    if flags & re.VERBOSE:
        return []
    ignore_case = ignore_case or bool(flags & re.IGNORECASE)
    out: list[str] = []
    _walk(list(parsed), out)
    seen: set[str] = set()
    result = []
    for lit in out:
        if len(lit) < MIN_LITERAL or "\n" in lit or "\r" in lit:
            continue
        # The index folds ASCII case only; non-ASCII literals are unsafe to
        # prefilter case-insensitively.
        if ignore_case and not lit.isascii():
            continue
        key = lit.lower() if ignore_case else lit
        if key not in seen:
            seen.add(key)
            result.append(lit)
    # The most selective (longest) literals first; a handful is plenty.
    result.sort(key=len, reverse=True)
    return result[:4]


def _walk(seq: list, out: list[str]) -> None:
    run: list[str] = []

    def end_run() -> None:
        if run:
            out.append("".join(run))
            run.clear()

    for op, arg in seq:
        if op is _c.LITERAL:
            run.append(chr(arg))
            continue
        end_run()
        if op is _c.SUBPATTERN:
            # arg = (group, add_flags, del_flags, pattern); skip groups that
            # change flags, recurse into the rest (their content is required).
            _, add_flags, del_flags, sub = arg
            if not add_flags and not del_flags:
                _walk(list(sub), out)
        elif op in (_c.MAX_REPEAT, _c.MIN_REPEAT, getattr(_c, "POSSESSIVE_REPEAT", None)):
            lo, _hi, sub = arg
            if lo >= 1:
                _walk(list(sub), out)
        elif op is getattr(_c, "ATOMIC_GROUP", None):
            _walk(list(arg), out)
        # BRANCH, IN, ANY, AT, ASSERT, GROUPREF...: nothing is required.
    end_run()
