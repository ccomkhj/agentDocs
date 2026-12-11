"""Turn uploaded files into plain, line-addressable text.

``parse(filename, data)`` never raises. It returns a :class:`Parsed` holding the extracted text
(markdown-flavoured where that is natural) and the detected ``kind``. Plain-text files come back
byte-exact apart from BOM removal and newline normalisation, so agents can edit them by exact
string replacement; every other format is a read-only derived view.

Third-party parsing libraries are imported lazily: importing this module is cheap, and a missing
library degrades to ``Parsed(None, kind)`` with a logged warning.
"""

from __future__ import annotations

import datetime
import io
import logging
import mimetypes
import re
import zipfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from html.parser import HTMLParser

__all__ = ["Parsed", "guess_content_type", "parse", "register_parser"]

log = logging.getLogger(__name__)

MAX_TEXT_CHARS = 20_000_000  # cap on extracted text, in characters
MAX_SHEET_ROWS = 10_000  # cap on rows rendered per spreadsheet sheet
MAX_ZIP_BYTES = 512 * 1024 * 1024  # cap on the unpacked size of an OOXML container

_TEXT_EXTS = """
md markdown mdx txt text rst adoc org csv tsv tab json jsonl ndjson json5 geojson yaml yml toml
xml xsd xsl xslt svg ini cfg conf properties env log sql tex bib sty srt vtt diff patch
py pyi pyx js mjs cjs jsx ts tsx java kt kts scala groovy gradle c h cc cpp cxx hpp hh hxx cs fs
go rs rb php pl pm swift m mm r jl lua dart ex exs erl hs ml clj cljs lisp el scm sh bash zsh
fish ps1 bat cmd vim css scss sass less vue svelte astro graphql gql proto thrift tf tfvars hcl
cmake mk nix zig nim sol tcl awk asm s v sv vhd lock ipynb
"""
_BINARY_EXTS = """
doc ppt xls png jpg jpeg gif bmp tif tiff webp ico heic avif psd mp3 wav flac ogg m4a aac opus wma
mp4 mov avi mkv webm wmv flv m4v mpg mpeg zip tar gz tgz bz2 xz 7z rar zst jar war whl exe dll so
dylib o a class pyc wasm iso dmg sqlite db woff woff2 ttf otf eot parquet npy npz pkl
"""

_OOXML = "application/vnd.openxmlformats-officedocument."
_CONTENT_TYPES = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".rst": "text/x-rst",
    ".json": "application/json",
    ".jsonl": "application/jsonl",
    ".xml": "application/xml",
    ".svg": "image/svg+xml",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".toml": "application/toml",
    ".gz": "application/gzip",
    ".tgz": "application/gzip",
    ".ts": "text/x-typescript",
    ".tsx": "text/x-typescript",
    ".docx": _OOXML + "wordprocessingml.document",
    ".pptx": _OOXML + "presentationml.presentation",
    ".xlsx": _OOXML + "spreadsheetml.sheet",
}
_TYPE_EXTS = {
    "application/pdf": ".pdf",
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    **{ctype: ext for ext, ctype in _CONTENT_TYPES.items() if ctype.startswith(_OOXML)},
}
# Built-in table only: system mime.types files map .ts, .rs, .m and friends to nonsense.
_MIME = mimetypes.MimeTypes()
_ZIP_PARTS = {
    "word/document.xml": ".docx",
    "ppt/presentation.xml": ".pptx",
    "xl/workbook.xml": ".xlsx",
}

_BOMS = ((b"\xef\xbb\xbf", "utf-8"), (b"\xff\xfe", "utf-16-le"), (b"\xfe\xff", "utf-16-be"))
# Control bytes that do not occur in ordinary text (tab, newlines, backspace, escape are fine).
_CONTROL_BYTES = bytes(sorted(set(range(32)) - set(b"\t\n\r\f\v\x08\x1b"))) + b"\x7f"
_LINE_BREAKS = re.compile(r"\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]")
_BLANK_LINES = re.compile(r"\n{3,}")
# Derived text: exotic line separators become "\n" and other control characters are dropped, so
# every way of splitting lines agrees on the line numbers.
_CLEAN = {c: None for c in (*range(9), *range(14, 32), 0x7F)}
_CLEAN.update(dict.fromkeys((0x0B, 0x0C, 0x1C, 0x1D, 0x1E, 0x85, 0x2028, 0x2029), "\n"))

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_DOCX_BREAKS = {"tab": "\t", "noBreakHyphen": "-"}  # w:br and w:cr become "\n"
_MC_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"


@dataclass(frozen=True)
class Parsed:
    """Result of :func:`parse`: the extracted text (``None`` if there is none) and its kind."""

    text: str | None
    kind: str

    @property
    def editable(self) -> bool:
        """True when the stored bytes *are* the text, so in-place text edits are safe."""
        return self.kind == "text" and self.text is not None


class _NoText(Exception):
    """Raised by a parser when a valid file contains no extractable text (e.g. a scanned PDF)."""


# ---- shared helpers ----
def _ext(filename: str) -> str:
    """Lowercase extension including the dot; ``""`` for dotfiles and extension-less names."""
    name = str(filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    stem, dot, ext = name.rpartition(".")
    return f".{ext.lower()}" if dot and stem and ext else ""


def _newlines(text: str) -> str:
    """Normalise CRLF and lone CR line endings to ``"\\n"``."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _decode_text(data: bytes) -> str | None:
    """Decode bytes that look like text; ``None`` means the content is binary.

    A UTF-8/UTF-16 BOM decides the encoding. Otherwise UTF-8 is tried first and cp1252/latin-1
    serve as fallbacks, provided there are no NUL bytes and few control characters.
    """
    encodings = ["utf-8", "cp1252", "latin-1"]
    for bom, encoding in _BOMS:
        if data.startswith(bom):
            data, encodings = data[len(bom) :], [encoding]
            break
    else:
        controls = len(data) - len(data.translate(None, _CONTROL_BYTES))
        if b"\x00" in data or controls > 0.05 * len(data):
            return None
    for encoding in encodings:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        return None if "\x00" in text else text
    return None


def _tidy(text: str, truncated: bool = False) -> str:
    """Normalise derived text: "\\n" newlines, no trailing whitespace, single blank lines."""
    text = _newlines(text).translate(_CLEAN)
    text = "\n".join(line.rstrip() for line in text.split("\n")).strip("\n")
    text = _BLANK_LINES.sub("\n\n", text)
    if truncated or len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS].rstrip() + "\n... (truncated)"
    return text


def _collect(lines: Iterable[str]) -> str:
    """Join parser output lines, abandoning the parser once the text cap is exceeded."""
    out: list[str] = []
    size = 0
    for line in lines:
        out.append(line)
        size += len(line) + 1
        if size > MAX_TEXT_CHARS:
            return _tidy("\n".join(out), truncated=True)
    return _tidy("\n".join(out))


def _md_table(rows: list[list[str]]) -> Iterator[str]:
    """Yield the lines of a GitHub-markdown table; the first row is the header."""
    width = max((len(row) for row in rows), default=0)
    for index, row in enumerate(rows):
        cells = [_LINE_BREAKS.sub("<br>", cell.strip()).replace("|", "\\|") for cell in row]
        yield "| " + " | ".join(cells + [""] * (width - len(cells))) + " |"
        if index == 0:
            yield "|" + " --- |" * width


def _check_zip(data: bytes) -> None:
    """Reject OOXML containers that would unpack to an unreasonable size (zip bombs)."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sum(info.file_size for info in archive.infolist()) > MAX_ZIP_BYTES:
            raise ValueError(f"archive unpacks to more than {MAX_ZIP_BYTES} bytes")


# ---- PDF ----
def _pdf_lines(data: bytes) -> Iterator[str]:
    """Yield the text of each page under a ``<!-- page N -->`` marker line."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("PDF is password-protected")
    found = False
    for number, page in enumerate(reader.pages, 1):
        try:
            text = _tidy(page.extract_text() or "")
        except Exception as exc:  # one broken page must not lose the others
            log.warning("could not extract text from PDF page %d: %s", number, exc)
            text = ""
        found = found or bool(text)
        yield f"<!-- page {number} -->"
        if text:
            yield text
        yield ""
    if not found:
        raise _NoText("PDF has no text layer")


# ---- DOCX ----
def _docx_text(p) -> str:
    """Text of one ``w:p``: runs, hyperlinks and tracked insertions, but not nested text boxes."""
    parts = []
    for node in p.iter(_W + "t", _W + "tab", _W + "br", _W + "cr", _W + "noBreakHyphen"):
        if next(node.iterancestors(_W + "p")) is not p:
            continue  # belongs to a paragraph inside a text box anchored here
        tag = node.tag[len(_W) :]
        parts.append((node.text or "") if tag == "t" else _DOCX_BREAKS.get(tag, "\n"))
    return "".join(parts)


def _docx_para(p, styles: dict[str, str]) -> str:
    """Render a paragraph as markdown: heading, list item or plain text."""
    text = _docx_text(p).strip()
    if not text:
        return ""
    style = p.find(f"{_W}pPr/{_W}pStyle")
    name = styles.get(style.get(_W + "val"), "") if style is not None else ""
    heading = re.fullmatch(r"heading ([1-9])", name)
    if heading or name == "title":
        level = min(int(heading.group(1)), 6) if heading else 1
        return "#" * level + " " + " ".join(text.split())
    if name.startswith("list") or p.find(f"{_W}pPr/{_W}numPr") is not None:
        level = p.find(f"{_W}pPr/{_W}numPr/{_W}ilvl")
        depth = int(level.get(_W + "val", "0")) if level is not None else 0
        return "  " * depth + "- " + " ".join(text.split())
    return text


def _docx_rows(tbl, styles: dict[str, str]) -> list[list[str]]:
    """Cell texts of a ``w:tbl``; horizontally merged cells are padded to keep columns aligned."""
    rows = []
    for tr in tbl.iterchildren(_W + "tr"):
        row: list[str] = []
        for tc in tr.iterchildren(_W + "tc"):
            span = tc.find(f"{_W}tcPr/{_W}gridSpan")
            row.append("\n".join(_docx_blocks(tc, styles, in_cell=True)))
            row += [""] * (int(span.get(_W + "val", "1")) - 1 if span is not None else 0)
        rows.append(row)
    return rows


def _docx_blocks(parent, styles: dict[str, str], in_cell: bool = False) -> Iterator[str]:
    """Yield markdown blocks for the children of a body, cell or text box in document order."""
    for el in parent.iterchildren("*"):
        tag = el.tag[len(_W) :] if el.tag.startswith(_W) else ""
        if tag == "p":
            block = _docx_para(el, styles)
            if block:
                yield block
            for box in el.iter(_W + "txbxContent"):
                nested = next(box.iterancestors(_W + "p")) is not el
                if not nested and all(a.tag != _MC_FALLBACK for a in box.iterancestors()):
                    yield from _docx_blocks(box, styles, in_cell)
        elif tag == "tbl":
            rows = _docx_rows(el, styles)
            # A table nested in a cell cannot be a markdown table: flatten it, one line per row.
            lines = (" / ".join(row) for row in rows) if in_cell else _md_table(rows)
            yield "\n".join(lines)
        elif tag in ("sdt", "sdtContent", "ins", "customXml", "smartTag"):
            yield from _docx_blocks(el, styles, in_cell)


def _docx_lines(data: bytes) -> Iterator[str]:
    """Yield a .docx body as markdown, paragraphs and tables interleaved in true order."""
    import docx

    _check_zip(data)
    document = docx.Document(io.BytesIO(data))
    styles = {s.style_id: (s.name or "").lower() for s in document.styles}
    previous_was_list = False
    for block in _docx_blocks(document.element.body, styles):
        is_list = block.lstrip().startswith("- ")
        if not (is_list and previous_was_list):
            yield ""  # blank line between blocks, but keep consecutive list items together
        yield block
        previous_was_list = is_list


# ---- PPTX ----
def _pptx_shapes(shapes, skip=None) -> Iterator[str]:
    """Yield the text of each shape in order, descending into groups and tables."""
    for shape in shapes:
        if skip is not None and shape._element is skip:
            continue
        if hasattr(shape, "shapes"):
            yield from _pptx_shapes(shape.shapes)
        elif getattr(shape, "has_table", False):
            rows = [[cell.text for cell in row.cells] for row in shape.table.rows]
            yield "\n".join(_md_table(rows))
        elif shape.has_text_frame and shape.text_frame.text.strip():
            yield shape.text_frame.text.strip()


def _pptx_lines(data: bytes) -> Iterator[str]:
    """Yield each slide as ``## Slide N[: Title]``, its shape texts and its speaker notes."""
    from pptx import Presentation

    _check_zip(data)
    for number, slide in enumerate(Presentation(io.BytesIO(data)).slides, 1):
        title_shape = slide.shapes.title
        title = " ".join(title_shape.text_frame.text.split()) if title_shape is not None else ""
        yield f"## Slide {number}: {title}" if title else f"## Slide {number}"
        yield ""
        skip = title_shape._element if title_shape is not None else None
        for block in _pptx_shapes(slide.shapes, skip):
            yield block
            yield ""
        notes = slide.notes_slide.notes_text_frame if slide.has_notes_slide else None
        if notes is not None and notes.text.strip():
            yield "Notes:"
            yield notes.text.strip()
            yield ""


# ---- XLSX ----
def _xlsx_cell(value: object) -> str:
    """Format a cell value: no spurious ``.0`` on numbers, ISO dates, TRUE/FALSE booleans."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float):
        return f"{value:.15g}"
    if isinstance(value, datetime.datetime) and value.time() == datetime.time(0):
        value = value.date()
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    return str(value)


def _xlsx_lines(data: bytes) -> Iterator[str]:
    """Yield each sheet as ``## Sheet: name`` followed by a markdown table of its rows."""
    from openpyxl import load_workbook

    _check_zip(data)
    workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        for sheet in workbook.worksheets:
            yield f"## Sheet: {sheet.title}"
            yield ""
            sheet.reset_dimensions()  # distrust the declared size: it can pad rows to 16k cells
            rows: list[list[str]] = []
            extra = 0
            for values in sheet.iter_rows(values_only=True):
                if len(rows) >= MAX_SHEET_ROWS:  # past the cap: only count non-empty rows
                    extra += any(value not in (None, "") for value in values)
                    continue
                cells = [_xlsx_cell(value) for value in values]
                while cells and not cells[-1].strip():
                    cells.pop()
                if cells:
                    rows.append(cells)
            yield from _md_table(rows)
            if extra:
                yield f"... (truncated, {extra} more rows)"
            yield ""
    finally:
        workbook.close()


# ---- HTML ----
_HTML_SKIP = frozenset({"script", "style", "noscript", "template", "svg"})
_HTML_HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
# Block-level tags: "tight" ones only break the line, "loose" ones are set off by a blank line.
_HTML_TIGHT = "br div li tr td th dt dd caption figcaption summary option"
_HTML_LOOSE = (
    "p h1 h2 h3 h4 h5 h6 ul ol pre table blockquote hr dl figure section article header footer "
    "main nav aside form fieldset address details body html"
)
_HTML_BLOCKS = dict.fromkeys(_HTML_TIGHT.split(), False) | dict.fromkeys(_HTML_LOOSE.split(), True)


class _HTMLText(HTMLParser):
    """Collect readable, markdown-flavoured lines from an HTML document.

    ``<head>`` needs no special casing: everything it may contain is either void, in
    ``_HTML_SKIP`` or the ``<title>``, which becomes a leading ``# title`` line.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self._title: list[str] = []
        self._in_title = False
        self._cur: list[str] = []  # pieces of the line (or table cell) being built
        self._prefix = ""  # "# " / "- " marker waiting for the next line of text
        self._skip = 0  # nesting depth inside ignored elements
        self._pre = 0
        self._lists = 0
        self._row: list[str] | None = None  # cells of the open <tr>
        self._links: list[tuple[str, int]] = []

    def _break(self, blank: bool = False) -> None:
        """End the current line; inside a table row block boundaries only separate words."""
        if self._row is not None:
            self._cur.append(" ")
            return
        raw = "".join(self._cur)
        text = raw.rstrip() if self._pre else " ".join(raw.split())
        self._cur = []
        if text:
            self.lines.append(self._prefix + text)
            self._prefix = ""
        elif self._pre:
            blank = True  # keep (single) blank lines inside <pre>
        if blank and self.lines and self.lines[-1] and not self._prefix:
            self.lines.append("")

    def _end_cell(self, keep_empty: bool) -> None:
        text = " ".join("".join(self._cur).split())
        self._cur = []
        if self._row is not None and (text or keep_empty):
            self._row.append(text)

    def _end_row(self) -> None:
        if self._row is None:
            return
        self._end_cell(keep_empty=False)
        row, self._row = self._row, None
        if any(row):
            self.lines.append(" ".join(" | ".join(row).split()))

    def _boundary(self, tag: str) -> None:
        """Break the line at a block tag; a list nested in a list item gets no blank line."""
        if tag in ("table", "tr"):
            self._end_row()
        self._break(blank=_HTML_BLOCKS[tag] and not (tag in ("ul", "ol") and self._lists))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _HTML_SKIP:
            self._skip += 1
        if self._skip:
            return
        if tag == "title":
            self._in_title = not self._title
        elif tag == "a":
            href = (dict(attrs).get("href") or "").strip()
            is_absolute = re.match(r"https?://", href, re.I)
            self._links.append((href if is_absolute else "", len(self._cur)))
        elif tag in ("td", "th") and self._row is not None:
            self._end_cell(keep_empty=False)  # also closes a cell whose end tag was omitted
        elif tag in _HTML_BLOCKS:
            self._boundary(tag)
            if tag in ("ul", "ol"):
                self._lists += 1
            elif tag == "pre":
                self._pre += 1
            elif tag == "tr":
                self._row = []
            elif tag == "li" and self._row is None:
                self._prefix = "  " * max(self._lists - 1, 0) + "- "
            elif tag in _HTML_HEADINGS and self._row is None:
                self._prefix = "#" * int(tag[1]) + " "

    def handle_endtag(self, tag: str) -> None:
        if tag in _HTML_SKIP:
            self._skip = max(self._skip - 1, 0)
        elif self._skip:
            return
        elif tag == "title":
            self._in_title = False
        elif tag == "a" and self._links:
            href, start = self._links.pop()
            if href and "".join(self._cur[start:]).strip() != href:
                self._cur.append(f" ({href})")
        elif tag in ("td", "th") and self._row is not None:
            self._end_cell(keep_empty=True)
        elif tag in _HTML_BLOCKS:
            if tag in ("ul", "ol"):
                self._lists = max(self._lists - 1, 0)
            self._boundary(tag)
            if tag == "pre":
                self._pre = max(self._pre - 1, 0)
            if tag in ("li", "ul", "ol") or tag in _HTML_HEADINGS:
                self._prefix = ""  # an empty heading or item must not mark the next line

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._in_title:
            self._title.append(data)
        elif self._pre and self._row is None:
            first, *rest = data.split("\n")
            self._cur.append(first)
            for line in rest:
                self._break()
                self._cur.append(line)
        else:
            self._cur.append(data)

    def finish(self) -> list[str]:
        """Flush pending text and return all lines, the title first."""
        self.close()
        self._end_row()
        self._break()
        title = " ".join("".join(self._title).split())
        return [f"# {title}", "", *self.lines] if title else self.lines


def _html_lines(data: bytes) -> list[str]:
    """Readable text of an HTML document."""
    text = _decode_text(data)
    parser = _HTMLText()
    parser.feed(_newlines(data.decode("utf-8", "replace") if text is None else text))
    return parser.finish()


# ---- dispatch ----
_Parser = Callable[[bytes], "str | Iterable[str] | None"]
_TEXT: tuple[_Parser | None, str] = (None, "text")
_BINARY: tuple[_Parser | None, str] = (None, "binary")
_PARSERS: dict[str, tuple[_Parser | None, str]] = {
    **dict.fromkeys((f".{ext}" for ext in _TEXT_EXTS.split()), _TEXT),
    **dict.fromkeys((f".{ext}" for ext in _BINARY_EXTS.split()), _BINARY),
    ".pdf": (_pdf_lines, "pdf"),
    ".docx": (_docx_lines, "docx"),
    ".pptx": (_pptx_lines, "pptx"),
    ".xlsx": (_xlsx_lines, "xlsx"),
    ".xlsm": (_xlsx_lines, "xlsx"),
    ".html": (_html_lines, "html"),
    ".htm": (_html_lines, "html"),
    ".xhtml": (_html_lines, "html"),
}


def _sniff(data: bytes) -> tuple[_Parser | None, str]:
    """Pick a parser from the content alone: PDF magic, OOXML zip members, else text-or-binary."""
    if b"%PDF-" in data[:1024]:
        return _PARSERS[".pdf"]
    if data.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                names = set(archive.namelist())
        except Exception:
            return _BINARY
        return next((_PARSERS[ext] for part, ext in _ZIP_PARTS.items() if part in names), _BINARY)
    return _TEXT


def parse(filename: str, data: bytes, content_type: str | None = None) -> Parsed:
    """Extract text from ``data``. Never raises: failures are logged and give ``Parsed(None, kind)``.

    The parser is chosen by file extension, then by ``content_type``, then by sniffing the bytes.
    Plain text is returned exactly (minus BOM, with ``"\\n"`` newlines) and is never truncated;
    text derived from other formats is tidied and capped at ``MAX_TEXT_CHARS``.
    """
    kind = "binary"
    try:
        data = bytes(data)
        by_type = _TYPE_EXTS.get((content_type or "").split(";")[0].strip().lower(), "")
        fn, kind = _PARSERS.get(_ext(filename)) or _PARSERS.get(by_type) or _sniff(data)
        if fn is None:  # plain text (kept exact) or known binary
            text = _decode_text(data) if kind == "text" else None
            return Parsed(None, "binary") if text is None else Parsed(_newlines(text), "text")
        result = fn(data)
        if result is None:
            return Parsed(None, kind)
        if isinstance(result, str):
            return Parsed(_newlines(result) if kind == "text" else _tidy(result), kind)
        return Parsed(_collect(result), kind)
    except _NoText:
        return Parsed(None, kind)
    except Exception as exc:
        log.warning("could not parse %r as %s: %s: %s", filename, kind, type(exc).__name__, exc)
        return Parsed(None, kind)


def register_parser(extensions: Iterable[str], fn: Callable[[bytes], str], kind: str) -> None:
    """Register ``fn(data) -> text`` for file extensions such as ``".epub"`` (overrides built-ins).

    ``fn`` may raise; :func:`parse` turns that into ``Parsed(None, kind)``. Its output is tidied
    like that of the built-in parsers. Use the kind ``"text"`` only if ``fn`` merely decodes the
    bytes, because that kind marks files as editable (and skips the tidying).
    """
    if not callable(fn) or not isinstance(kind, str) or not kind:
        raise TypeError("register_parser needs a callable and a non-empty kind")
    for ext in [extensions] if isinstance(extensions, str) else list(extensions):
        ext = ext.strip().lower()
        if not ext.strip("."):
            raise ValueError(f"invalid extension: {ext!r}")
        _PARSERS[ext if ext.startswith(".") else f".{ext}"] = (fn, kind)


def guess_content_type(filename: str) -> str:
    """Best-effort MIME type from the file name; ``application/octet-stream`` when unknown."""
    ext = _ext(filename)
    if ext in _CONTENT_TYPES:
        return _CONTENT_TYPES[ext]
    guessed = _MIME.guess_type(f"file{ext}", strict=False)[0]
    if _PARSERS.get(ext) == _TEXT:
        return guessed if guessed and guessed.startswith("text/") else "text/plain"
    return guessed or mimetypes.guess_type(f"file{ext}")[0] or "application/octet-stream"
