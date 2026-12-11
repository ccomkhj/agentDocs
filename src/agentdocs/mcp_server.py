"""The MCP surface: a handful of filesystem-shaped tools agents already know.

Tool output is plain text tuned for a model's context window (ripgrep-style
grep, `cat -n` style read), never raw JSON dumps.
"""

# No `from __future__ import annotations` here: the MCP SDK builds each tool's
# JSON schema from real annotation objects.
import functools
import inspect
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Annotated, Literal

import anyio
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from . import __version__
from .errors import AgentDocsError
from .models import READY
from .service import Drive

INSTRUCTIONS = """\
agentDocs is a shared file drive with search. Files of any format (PDF, Word, \
PowerPoint, Excel, HTML, Markdown, code...) are stored as-is and exposed as text \
with line numbers.

How to find things:
- `search`: you know WHAT you are looking for but not the exact words or the file. \
Hybrid ranking (keywords + meaning). Start here for questions.
- `grep`: you know an exact string, identifier or regex pattern.
- `glob` / `ls`: you know (part of) a file name or want to explore the tree.
Then `read` the returned path at the returned line numbers for full context. \
Cite sources as path:line.

Paths are absolute, e.g. /reports/2024/q3.pdf."""

RO = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)
RW = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
DESTRUCTIVE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)

Resolver = Callable[[Mapping[str, str] | None], Drive]


def _size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def _date(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def build_mcp(resolve: Resolver, *, read_only: bool = False) -> MCPServer:
    """Create the MCP server. `resolve(headers)` returns the caller's Drive."""
    mcp = MCPServer(
        "agentdocs",
        title="agentDocs",
        instructions=INSTRUCTIONS,
        version=__version__,
        website_url="https://github.com/ccomkhj/agentDocs",
    )

    def tool(annotations: ToolAnnotations):
        """Register a sync `fn(drive, ...)` as an async tool running off the event loop."""

        def decorator(fn):
            @functools.wraps(fn)
            async def wrapper(*args, ctx: Context, **kwargs):
                def call() -> str:
                    try:
                        return fn(resolve(ctx.headers), *args, **kwargs)
                    except AgentDocsError as e:
                        raise ToolError(str(e)) from None

                return await anyio.to_thread.run_sync(call)

            # Expose `fn`'s parameters minus the injected `drive`, plus `ctx`.
            wrapper.__signature__ = _tool_signature(fn)
            wrapper.__annotations__ = {
                k: v for k, v in fn.__annotations__.items() if k not in ("drive", "return")
            } | {"ctx": Context, "return": str}
            mcp.add_tool(wrapper, annotations=annotations, structured_output=False)
            return fn

        return decorator

    # ------------------------------------------------------------------ search
    @tool(RO)
    def search(
        drive: Drive,
        query: Annotated[str, Field(description="What you are looking for: a question, topic "
                                    'or keywords. Put "exact phrases" in double quotes.')],
        path: Annotated[str, Field(description="Directory or file to search within.")] = "/",
        glob: Annotated[str | None, Field(description="Only search files matching this glob, "
                                          "e.g. '*.pdf' or 'contracts/**'.")] = None,
        mode: Annotated[Literal["hybrid", "keyword", "semantic"], Field(
            description="hybrid (default) fuses keyword and semantic ranking; keyword is "
            "BM25 only; semantic is embeddings only.")] = "hybrid",
        limit: Annotated[int, Field(description="Maximum passages to return.", ge=1, le=50)] = 8,
    ) -> str:  # fmt: skip
        """Find the most relevant passages across all files, ranked by keywords AND meaning.

        Use this first when you have a question or topic but do not know the exact wording
        or which file holds the answer. Returns passages with their file path and line
        range; call `read` on a result for surrounding context. Use `grep` instead for
        exact strings or patterns.
        """
        res = drive.search(query, path=path, glob=glob, mode=mode, limit=limit)
        if not res.hits:
            note = f" ({res.note})" if res.note else ""
            return (f"No results for {query!r}{note}. Try different wording, a broader path, "
                    "or `grep` for an exact string.")  # fmt: skip
        noun = "passage" if len(res.hits) == 1 else "passages"
        out = [f"{len(res.hits)} {noun} for {query!r} ({res.mode} search)"
               + (f" - note: {res.note}" if res.note else "")]  # fmt: skip
        for i, h in enumerate(res.hits, start=1):
            via = "+".join(
                n for n, r in (("keyword", h.keyword_rank), ("semantic", h.semantic_rank)) if r
            )
            where = f"{h.path}:{h.start_line}-{h.end_line}" if h.end_line else h.path
            head = f"[{i}] {where}  (score {h.score:.2f}, {via})"
            if h.heading:
                head += f"  § {h.heading}"
            out.append(head + "\n" + (h.text or "(no text content; matched on file name)"))
        return "\n\n".join(out)

    @tool(RO)
    def grep(
        drive: Drive,
        pattern: Annotated[str, Field(description="Regular expression (Python/PCRE style), "
                                      r"matched per line. Escape literals: 'foo\(bar\)'.")],
        path: Annotated[str, Field(description="Directory or file to search within.")] = "/",
        glob: Annotated[str | None, Field(description="Only search files matching this glob, "
                                          "e.g. '*.md' or 'src/**/*.py'.")] = None,
        ignore_case: Annotated[bool, Field(description="Case-insensitive matching.")] = False,
        context: Annotated[int, Field(description="Lines of context to show before and after "
                                      "each match.", ge=0, le=20)] = 0,
        output_mode: Annotated[Literal["content", "files_with_matches", "count"], Field(
            description="content: matching lines with line numbers (default); "
            "files_with_matches: only file paths; count: matches per file.")] = "content",
        limit: Annotated[int, Field(description="Maximum matching lines (or files) to return.",
                                    ge=1, le=1000)] = 50,
    ) -> str:  # fmt: skip
        """Search file contents with a regular expression, like ripgrep.

        Works on the extracted text of every file, including PDFs and Office documents.
        Use this when you know an exact string, identifier, number or pattern. Results
        are `line:text` grouped by file; `read` a path for more context.
        """
        res = drive.grep(
            pattern, path=path, glob=glob, ignore_case=ignore_case, context=context,
            limit=limit, files_only=output_mode == "files_with_matches",
        )  # fmt: skip
        more = "\n(results truncated; narrow the path/glob or raise the limit)"
        if not res.counts:
            return f"No matches for /{pattern}/." + (
                " (search stopped early: time limit)" if res.truncated else ""
            )
        if output_mode == "files_with_matches":
            return "\n".join(res.counts) + (more if res.truncated else "")
        if output_mode == "count":
            return "\n".join(f"{p}:{n}" for p, n in res.counts.items()) + (
                more if res.truncated else ""
            )
        # Merge matches and their context per file, then print ripgrep style:
        # `12:matching line`, `13-context line`, `--` between separate regions.
        by_file: dict[str, dict[int, tuple[str, bool]]] = {}
        for m in res.matches:
            lines = by_file.setdefault(m.path, {})
            first = m.line - len(m.before)
            for i, text in enumerate(m.before):
                lines.setdefault(first + i, (text, False))
            lines[m.line] = (m.text, True)
            for i, text in enumerate(m.after, start=1):
                lines.setdefault(m.line + i, (text, False))
        out: list[str] = []
        for file_path, lines in by_file.items():
            out.append(("\n" if out else "") + file_path)
            prev = None
            for n in sorted(lines):
                if context and prev is not None and n > prev + 1:
                    out.append("--")
                text, is_match = lines[n]
                out.append(f"{n}{':' if is_match else '-'}{text}")
                prev = n
        return "\n".join(out) + (more if res.truncated else "")

    @tool(RO)
    def glob(
        drive: Drive,
        pattern: Annotated[str, Field(description="Glob such as '**/*.pdf', 'reports/2024-*' "
                                      "or '*budget*'. '*' stays within a directory, '**' "
                                      "crosses directories.")],
        path: Annotated[str, Field(description="Directory to search under.")] = "/",
        limit: Annotated[int, Field(description="Maximum files to return.", ge=1, le=2000)] = 200,
    ) -> str:  # fmt: skip
        """Find files by name pattern. Returns paths, most recently modified first."""
        files = drive.glob(pattern, path, limit=limit + 1)
        if not files:
            return f"No files match {pattern!r} under {path}."
        out = [f"{f.path}  ({_size(f.size)}, {_date(f.updated_at)})" for f in files[:limit]]
        if len(files) > limit:
            out.append(f"(more than {limit} matches; refine the pattern)")
        return "\n".join(out)

    @tool(RO)
    def ls(
        drive: Drive,
        path: Annotated[str, Field(description="Directory to list.")] = "/",
    ) -> str:
        """List a directory: subdirectories (with file counts) and files (with size and lines)."""
        entries = drive.ls(path)
        if not entries:
            return "The drive is empty. Use `write` to create a file." if path in ("/", "") else (
                f"{path} is empty."
            )  # fmt: skip
        out = []
        for e in entries[:1000]:
            if e.is_dir:
                plural = "file" if e.files == 1 else "files"
                out.append(f"{e.name}/  ({e.files} {plural}, {_size(e.size)})")
            else:
                detail = [e.kind or "file", _size(e.size)]
                if e.lines is not None:
                    detail.append(f"{e.lines} lines")
                if e.status and e.status != READY:
                    detail.append(e.status)
                out.append(f"{e.name}  ({', '.join(detail)}, {_date(e.updated_at)})")
        if len(entries) > 1000:
            out.append(f"... and {len(entries) - 1000} more entries; use `glob` to narrow down")
        return "\n".join(out)

    @tool(RO)
    def read(
        drive: Drive,
        path: Annotated[str, Field(description="Absolute path of the file.")],
        offset: Annotated[int, Field(description="Line number to start from (1-based).",
                                     ge=1)] = 1,
        limit: Annotated[int | None, Field(description="Number of lines to return "
                                           "(default: up to 2000).", ge=1)] = None,
    ) -> str:  # fmt: skip
        """Read a file as text with line numbers. PDFs and Office files are converted to text.

        For long files, read a window with `offset` and `limit` (e.g. around the line
        numbers returned by `search` or `grep`).
        """
        r = drive.read(path, offset, limit)
        if not r.lines:
            if r.total_lines == 0:
                return f"{r.file.path} is empty."
            return (
                f"{r.file.path} has only {r.total_lines} lines; offset {r.start} is past the end."
            )
        end = r.start + len(r.lines) - 1
        width = len(str(end))
        body = "\n".join(f"{n:>{width}}\t{line}" for n, line in enumerate(r.lines, start=r.start))
        head = f"{r.file.path} ({r.file.kind}, lines {r.start}-{end} of {r.total_lines})"
        tail = f"\n(file continues: read with offset={end + 1})" if r.truncated else ""
        return f"{head}\n{body}{tail}"

    if read_only:
        return mcp

    # ------------------------------------------------------------------ writes
    @tool(RW)
    def write(
        drive: Drive,
        path: Annotated[str, Field(description="Absolute path, e.g. /notes/meeting.md. "
                                   "Parent directories are implicit.")],
        content: Annotated[str, Field(description="Full text content of the file.")],
    ) -> str:  # fmt: skip
        """Create a text file, or overwrite an existing one. It is searchable immediately."""
        existed = drive.exists(path)
        rec = drive.write(path, content)
        verb = "Overwrote" if existed else "Created"
        return f"{verb} {rec.path} ({_size(rec.size)}, {rec.lines or 0} lines)."

    @tool(RW)
    def edit(
        drive: Drive,
        path: Annotated[str, Field(description="Absolute path of a text file.")],
        old_string: Annotated[str, Field(description="Exact text to replace, including "
                                         "whitespace. Must be unique in the file unless "
                                         "replace_all is set.")],
        new_string: Annotated[str, Field(description="Replacement text.")],
        replace_all: Annotated[bool, Field(description="Replace every occurrence.")] = False,
    ) -> str:  # fmt: skip
        """Replace an exact string in a text file (Markdown, code, CSV...). Read the file first."""
        rec = drive.edit(path, old_string, new_string, replace_all=replace_all)
        return f"Edited {rec.path} (now {rec.lines or 0} lines)."

    @tool(RW)
    def move(
        drive: Drive,
        source: Annotated[str, Field(description="Path of the file or directory to move.")],
        destination: Annotated[str, Field(description="New path. Must not exist yet.")],
    ) -> str:
        """Move or rename a file or a directory."""
        n = drive.move(source, destination)
        return f"Moved {source} -> {destination}" + (f" ({n} files)." if n != 1 else ".")

    @tool(DESTRUCTIVE)
    def delete(
        drive: Drive,
        path: Annotated[str, Field(description="Path of the file or directory to delete.")],
        recursive: Annotated[bool, Field(description="Required to delete a directory and "
                                         "everything in it.")] = False,
    ) -> str:  # fmt: skip
        """Permanently delete a file (or a directory with recursive=true)."""
        n = drive.delete(path, recursive=recursive)
        return f"Deleted {path}" + (f" ({n} files)." if n != 1 else ".")

    return mcp


def _tool_signature(fn) -> inspect.Signature:
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())[1:]
    params.append(inspect.Parameter("ctx", inspect.Parameter.KEYWORD_ONLY, annotation=Context))
    return sig.replace(parameters=params, return_annotation=str)
