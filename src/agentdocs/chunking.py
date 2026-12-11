"""Split text into line-addressable chunks.

Chunks never cut a line (so every hit maps to an exact line range an agent can
`read`), prefer to break at markdown headings and blank lines, and overlap a
little so a fact straddling a boundary is retrievable from either side.
"""

from __future__ import annotations

import re

from .models import Chunk

_HEADING = re.compile(r"^(#{1,6})[ \t]+(\S.*)$")  # the title is stripped by the caller
_FENCE = re.compile(r"^\s*(```|~~~)")


def chunk_text(
    text: str,
    *,
    target: int = 1200,
    hard_max: int = 2400,
    overlap: int = 150,
    headings: bool = True,
) -> list[Chunk]:
    """Chunk `text` into pieces of roughly `target` characters (at most ~`hard_max`).

    With `headings` off, `#` lines are ordinary text (source code, YAML, shell).
    """
    if not text or not text.strip():
        return []
    overlap = min(overlap, target // 2)
    chunks: list[Chunk] = []
    trail: list[tuple[int, str]] = []  # (level, title) of the open markdown headings
    buf: list[tuple[int, str]] = []  # (line number, text)
    size = 0  # characters in buf
    fresh = 0  # lines in buf that are not overlap from the previous chunk
    heading = ""  # heading trail in effect where buf starts
    in_fence = False

    def trail_str() -> str:
        return " > ".join(title for _, title in trail)

    def flush(keep_overlap: bool) -> None:
        nonlocal buf, size, fresh, heading
        if fresh:
            lo, hi = 0, len(buf) - 1  # trim blank lines at both ends
            while lo <= hi and not buf[lo][1].strip():
                lo += 1
            while hi >= lo and not buf[hi][1].strip():
                hi -= 1
            if lo <= hi:
                body = "\n".join(t for _, t in buf[lo : hi + 1])
                chunks.append(Chunk(len(chunks), buf[lo][0], buf[hi][0], body, heading))
        tail: list[tuple[int, str]] = []
        if keep_overlap and overlap > 0:
            used = 0
            for item in reversed(buf):
                used += len(item[1]) + 1
                if used > overlap:
                    break
                tail.insert(0, item)
            if len(tail) == len(buf):
                tail = []
        buf, fresh = tail, 0
        size = sum(len(t) + 1 for _, t in buf)
        heading = trail_str()

    for no, raw in enumerate(text.split("\n"), start=1):
        # A single enormous line (minified JSON, base64) is cut into pieces that
        # all carry the same line number.
        if len(raw) <= hard_max:
            pieces = [raw]
        else:
            pieces = [raw[i : i + target] for i in range(0, len(raw), target)]
        for line in pieces:
            if _FENCE.match(line):
                in_fence = not in_fence
            m = _HEADING.match(line) if headings and not in_fence else None
            if m:
                if size >= target // 3:  # a heading starts a new chunk
                    flush(keep_overlap=False)
                level = len(m.group(1))
                while trail and trail[-1][0] >= level:
                    trail.pop()
                trail.append((level, m.group(2).strip()[:120]))
                if not buf:
                    heading = trail_str()
            elif buf and (
                size + len(line) + 1 > hard_max  # would overflow
                or (size >= target and not line.strip())  # paragraph break
                or size >= target * 1.5  # no natural break in sight
            ):
                flush(keep_overlap=True)
            buf.append((no, line))
            size += len(line) + 1
            fresh += 1
    flush(keep_overlap=False)
    return chunks
