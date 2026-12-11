"""Tests for agentdocs.parsers. All fixtures are generated in memory at test time."""

from __future__ import annotations

import ast
import datetime
import io
import logging
import random
import sys
import zipfile
from pathlib import Path

import pytest

from agentdocs import parsers
from agentdocs.parsers import Parsed, guess_content_type, parse, register_parser

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
DOCX_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
TEXT_EXTS = (
    "md txt rst csv tsv json jsonl yaml yml toml xml ini cfg log sql tex py js ts go rs c h sh"
)
BINARY_EXTS = "doc ppt xls png jpg gif mp3 wav mp4 mov zip tar gz 7z exe"
HTML_TAGS = "p div li ul ol table tr td th pre h2 a b br hr script style title svg span"


# --------------------------------------------------------------------------- fixture builders


def make_pdf(pages: list[list[str]]) -> bytes:
    """Hand-craft a minimal valid PDF; each page is a list of text lines (may be empty)."""
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",  # the page tree, filled in below
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    kids = []
    for lines in pages:
        ops = ["BT", "/F1 12 Tf", "72 720 Td", "14 TL"]
        for line in lines:
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops += [f"({escaped}) Tj", "T*"]
        stream = "\n".join([*ops, "ET"]).encode("latin-1") if lines else b""
        number = len(objects) + 1
        kids.append(f"{number} 0 R")
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % (number + 1)
        )
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def encrypt_pdf(data: bytes, user_password: str) -> bytes:
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
    # RC4 needs no optional crypto backend.
    writer.encrypt(user_password=user_password, owner_password="owner", algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def save(document) -> bytes:
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_docx() -> bytes:
    import docx

    document = docx.Document()
    document.add_heading("Quarterly Report", 0)
    document.add_heading("Introduction", 1)
    document.add_paragraph("First paragraph.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "a|b"
    table.cell(1, 1).text = "line one\nline two"
    document.add_paragraph("Between the tables.")
    document.add_paragraph("apples", style="List Bullet")
    document.add_paragraph("pears", style="List Bullet")
    document.add_paragraph("step one", style="List Number")
    second = document.add_table(rows=2, cols=3)
    second.cell(0, 0).merge(second.cell(0, 1)).text = "Merged"
    second.cell(0, 2).text = "Right"
    for column, text in enumerate(["x", "y", "z"]):
        second.cell(1, column).text = text
    document.add_heading("Details", 3)
    document.add_paragraph("Last paragraph.")
    return save(document)


DOCX_EXPECTED = """\
# Quarterly Report

# Introduction

First paragraph.

| Name | Value |
| --- | --- |
| a\\|b | line one<br>line two |

Between the tables.

- apples
- pears
- step one

| Merged |  | Right |
| --- | --- | --- |
| x | y | z |

### Details

Last paragraph."""


def make_pptx() -> bytes:
    from pptx import Presentation
    from pptx.util import Inches

    box = (Inches(1), Inches(1), Inches(3), Inches(1))
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[5])  # title only
    slide.shapes.title.text = "Roadmap 2025"
    textbox = slide.shapes.add_textbox(*box)
    textbox.text_frame.text = "First line\nSecond line"
    textbox.text_frame.paragraphs[0].add_line_break()
    textbox.text_frame.paragraphs[0].add_run().text = "after soft break"
    group = slide.shapes.add_group_shape()
    group.shapes.add_textbox(*box).text_frame.text = "Inside a group"
    table = slide.shapes.add_table(2, 2, *box).table
    for (row, column), text in {(0, 0): "Q", (0, 1): "Goal", (1, 0): "Q1", (1, 1): "a|b"}.items():
        table.cell(row, column).text = text
    slide.notes_slide.notes_text_frame.text = "Mention the budget."
    blank = presentation.slides.add_slide(presentation.slide_layouts[6])  # no title placeholder
    blank.shapes.add_textbox(*box).text_frame.text = "Untitled slide body"
    return save(presentation)


PPTX_EXPECTED = """\
## Slide 1: Roadmap 2025

First line
after soft break
Second line

Inside a group

| Q | Goal |
| --- | --- |
| Q1 | a\\|b |

Notes:
Mention the budget.

## Slide 2

Untitled slide body"""


def make_xlsx() -> bytes:
    import openpyxl

    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Data"
    sheet.append([None, None, None])  # leading empty row is skipped
    sheet.append(["name", "qty", "price", "when", "ok", None, None])  # trailing empties dropped
    sheet.append(["a|b", 3.0, 2.5, datetime.datetime(2024, 1, 15), True])
    sheet.append([])
    sheet.append(["two\nlines", 10, 0.1 + 0.2, datetime.datetime(2024, 1, 15, 10, 30), False])
    sheet.append([None, 1e20, datetime.date(2020, 2, 2), datetime.time(1, 2, 3)])
    workbook.create_sheet("Empty")
    other = workbook.create_sheet("Other")
    other.append(["x"])
    other.append([-7])
    return save(workbook)


XLSX_EXPECTED = """\
## Sheet: Data

| name | qty | price | when | ok |
| --- | --- | --- | --- | --- |
| a\\|b | 3 | 2.5 | 2024-01-15 | TRUE |
| two<br>lines | 10 | 0.3 | 2024-01-15T10:30:00 | FALSE |
|  | 1e+20 | 2020-02-02 | 01:02:03 |  |

## Sheet: Empty

## Sheet: Other

| x |
| --- |
| -7 |"""

HTML = b"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Tom &amp; Jerry</title>
<style>p { color: red }</style><script>var x = "<p>not text</p>";</script></head>
<body>
<nav><a href="/relative">Home</a> <a href="https://example.com/docs">Docs</a>
<a href="https://a.example">https://a.example</a> <a href="mailto:x@example.com">Mail</a></nav>
<h1>Main   heading</h1>
<p>Hello <b>bold</b>
   world&nbsp;&copy; 2024 &lt;tag&gt;.</p>
<noscript>enable js</noscript><svg><title>icon</title><text>svg text</text></svg>
<ul><li>one</li><li>two<ul><li>nested</li></ul></li><li><p>three</p></li></ul>
<table><tr><th>H1</th><th>H2</th></tr><tr><td>a</td><td>b <i>c</i></td></tr></table>
<pre>
def f():
    return 1
</pre>
<div>first div</div><div>second div<br>after break</div>
<template><p>template text</p></template>
<h3>Sub</h3><p>Trailing.</p>
</body></html>"""

HTML_EXPECTED = """\
# Tom & Jerry

Home Docs (https://example.com/docs) https://a.example Mail

# Main heading

Hello bold world \u00a9 2024 <tag>.

- one
- two
  - nested
- three

H1 | H2
a | b c

def f():
    return 1

first div
second div
after break

### Sub

Trailing."""


@pytest.fixture(scope="module")
def samples() -> dict[str, bytes]:
    """One valid file per parsed format, keyed by extension."""
    return {
        ".pdf": make_pdf([["Hello World", "Second line (with parens)"]]),
        ".docx": make_docx(),
        ".pptx": make_pptx(),
        ".xlsx": make_xlsx(),
        ".html": HTML,
    }


@pytest.fixture
def registry(monkeypatch):
    """Let a test register parsers without leaking them into other tests."""
    monkeypatch.setattr(parsers, "_PARSERS", dict(parsers._PARSERS))


def warnings_in(caplog) -> list[logging.LogRecord]:
    return [
        r for r in caplog.records if r.name == parsers.__name__ and r.levelno >= logging.WARNING
    ]


# --------------------------------------------------------------------------- Parsed / module


def test_parsed_is_frozen_and_only_text_is_editable():
    parsed = Parsed("hello", "text")
    assert parsed == Parsed(text="hello", kind="text")
    assert parsed.editable is True
    with pytest.raises(AttributeError):
        parsed.text = "changed"  # type: ignore[misc]
    for kind in ("pdf", "docx", "pptx", "xlsx", "html", "binary", "epub"):
        assert Parsed("some text", kind).editable is False
    assert Parsed(None, "binary").editable is False


def test_optional_libraries_are_not_imported_at_module_level():
    tree = ast.parse(Path(parsers.__file__).read_text(encoding="utf-8"))
    top_level = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            top_level.add((node.module or "").split(".")[0])
    assert not top_level & {"pypdf", "docx", "pptx", "openpyxl", "lxml"}


# --------------------------------------------------------------------------- plain text


def test_text_is_preserved_exactly():
    source = "# Title  \n\n\n\tindented\ttabs   \ntrailing blank lines stay\n\n\n"
    parsed = parse("notes.md", source.encode())
    assert parsed == Parsed(source, "text")
    assert parsed.editable


def test_text_newlines_are_normalised():
    assert parse("a.txt", b"one\r\ntwo\rthree\n").text == "one\ntwo\nthree\n"


def test_text_utf8_and_bom():
    assert parse("a.txt", "héllo wörld ✓ 日本語".encode()).text == "héllo wörld ✓ 日本語"
    assert parse("a.txt", b"\xef\xbb\xbfwith bom\r\n").text == "with bom\n"


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be"])
def test_text_utf16_with_bom(encoding):
    bom = {"utf-16-le": b"\xff\xfe", "utf-16-be": b"\xfe\xff"}.get(encoding, b"")
    data = bom + "grüße\r\n日本".encode(encoding)
    assert parse("a.csv", data) == Parsed("grüße\n日本", "text")


def test_text_legacy_encodings():
    assert parse("a.txt", "café au lait".encode("latin-1")).text == "café au lait"
    assert parse("a.txt", b"\x93quoted\x94 \x80 5").text == "\u201cquoted\u201d \u20ac 5"  # cp1252
    assert parse("a.txt", b"caf\xe9 \x81").text == "caf\u00e9 \x81"  # not valid cp1252 -> latin-1


@pytest.mark.parametrize("name", ["empty.txt", "empty", "empty.unknownext", "empty.md"])
def test_empty_file_is_empty_text(name):
    assert parse(name, b"") == Parsed("", "text")


@pytest.mark.parametrize(
    "data",
    [
        b"text with a NUL \x00 byte",
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR",
        bytes(range(256)) * 4,
        b"\x01\x02\x03\x04\x05\x06\x07 mostly control characters",
        b"\xff\xfeodd",  # UTF-16 BOM but not decodable as UTF-16
        b"\xff\xfeh\x00\x00\x00",  # UTF-16 containing NUL characters
    ],
)
def test_binary_content_is_detected(data):
    for name in ("mystery", "mystery.dat", "claims-to-be.txt"):
        parsed = parse(name, data)
        assert parsed == Parsed(None, "binary")
        assert not parsed.editable


def test_text_allows_a_few_control_characters():
    log_line = b"\x1b[31mERROR\x1b[0m something failed\x07\n" * 3  # ANSI colours and a bell
    assert parse("app.log", log_line).text == log_line.decode()


@pytest.mark.parametrize("name", ["Makefile", ".gitignore", "LICENSE", "dir/sub/Dockerfile"])
def test_extensionless_files_sniff_as_text(name):
    assert parse(name, b"all:\n\techo hi\n") == Parsed("all:\n\techo hi\n", "text")


@pytest.mark.parametrize("ext", TEXT_EXTS.split())
def test_text_extensions(ext):
    assert parse(f"file.{ext}", b"key = value\n") == Parsed("key = value\n", "text")
    assert parse(f"FILE.{ext.upper()}", b"key = value\n").kind == "text"


def test_text_is_never_truncated(monkeypatch):
    monkeypatch.setattr(parsers, "MAX_TEXT_CHARS", 10)
    source = "line\n" * 100
    assert parse("big.txt", source.encode()).text == source  # editable text must stay exact


@pytest.mark.parametrize("ext", BINARY_EXTS.split())
def test_binary_extensions(ext):
    assert parse(f"file.{ext}", b"looks like text") == Parsed(None, "binary")


# --------------------------------------------------------------------------- PDF


def test_pdf_fixture_is_readable_by_pypdf():
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(make_pdf([["Hello World"], ["Bye"]])), strict=True)
    assert [page.extract_text() for page in reader.pages] == ["Hello World", "Bye"]


def test_pdf_single_page(samples):
    parsed = parse("doc.pdf", samples[".pdf"])
    assert parsed == Parsed("<!-- page 1 -->\nHello World\nSecond line (with parens)", "pdf")
    assert not parsed.editable


def test_pdf_page_markers_including_empty_pages():
    data = make_pdf([["Page one"], [], ["Page three", "more"], []])
    assert parse("doc.PDF", data).text == (
        "<!-- page 1 -->\nPage one\n\n"
        "<!-- page 2 -->\n\n"
        "<!-- page 3 -->\nPage three\nmore\n\n"
        "<!-- page 4 -->"
    )


def test_pdf_without_any_text_has_no_text(caplog):
    assert parse("scan.pdf", make_pdf([[], []])) == Parsed(None, "pdf")
    assert not warnings_in(caplog)  # a scanned PDF is not an error


def test_pdf_encrypted_with_empty_password_is_read(samples):
    data = encrypt_pdf(samples[".pdf"], user_password="")
    assert parse("locked.pdf", data).text.startswith("<!-- page 1 -->\nHello World")


def test_pdf_encrypted_with_password_has_no_text(samples, caplog):
    data = encrypt_pdf(samples[".pdf"], user_password="secret")
    assert parse("locked.pdf", data) == Parsed(None, "pdf")
    assert warnings_in(caplog)


def test_pdf_one_broken_page_does_not_lose_the_rest(monkeypatch, caplog):
    import pypdf

    original = pypdf.PageObject.extract_text

    def flaky(self, *args, **kwargs):
        text = original(self, *args, **kwargs)
        if "broken" in text:
            raise RuntimeError("boom")
        return text

    monkeypatch.setattr(pypdf.PageObject, "extract_text", flaky)
    text = parse("a.pdf", make_pdf([["good"], ["broken"], ["fine"]])).text
    assert text == "<!-- page 1 -->\ngood\n\n<!-- page 2 -->\n\n<!-- page 3 -->\nfine"
    assert "page 2" in warnings_in(caplog)[0].getMessage()


# --------------------------------------------------------------------------- DOCX


def test_docx_document_order_headings_lists_and_tables(samples):
    parsed = parse("report.docx", samples[".docx"])
    assert parsed == Parsed(DOCX_EXPECTED, "docx")
    assert not parsed.editable
    lines = parsed.text.split("\n")
    order = ["First paragraph.", "| Name | Value |", "Between the tables.", "- apples"]
    order += ["| Merged |  | Right |", "### Details"]
    assert [lines.index(item) for item in order] == sorted(lines.index(item) for item in order)


def test_docx_heading_levels_and_nested_lists():
    import docx
    from docx.oxml import parse_xml

    document = docx.Document()
    for level in (1, 2, 6, 9):
        document.add_heading(f"Level {level}", level)
    nested = document.add_paragraph("child item", style="List Bullet")
    num_pr = f'<w:numPr xmlns:w="{W_NS}"><w:ilvl w:val="2"/><w:numId w:val="1"/></w:numPr>'
    nested._p.get_or_add_pPr().append(parse_xml(num_pr))
    text = parse("h.docx", save(document)).text
    assert text == "# Level 1\n\n## Level 2\n\n###### Level 6\n\n###### Level 9\n\n    - child item"


def test_docx_tracked_changes_content_controls_and_text_boxes():
    import docx
    from docx.oxml import parse_xml

    ns = f'xmlns:w="{W_NS}" xmlns:v="urn:schemas-microsoft-com:vml"'
    document = docx.Document()
    paragraph = document.add_paragraph("Kept ")
    paragraph._p.append(parse_xml(f"<w:ins {ns}><w:r><w:t>inserted</w:t></w:r></w:ins>"))
    paragraph._p.append(parse_xml(f"<w:del {ns}><w:r><w:delText>deleted</w:delText></w:r></w:del>"))
    control = parse_xml(
        f"<w:sdt {ns}><w:sdtContent><w:p><w:r><w:t>In a content control</w:t></w:r></w:p>"
        "</w:sdtContent></w:sdt>"
    )
    paragraph._p.addnext(control)
    anchor = document.add_paragraph("Anchor")
    anchor._p.append(
        parse_xml(
            f"<w:r {ns}><w:pict><v:shape><v:textbox><w:txbxContent>"
            "<w:p><w:r><w:t>Box line 1</w:t></w:r></w:p><w:p><w:r><w:t>Box line 2</w:t></w:r></w:p>"
            "</w:txbxContent></v:textbox></v:shape></w:pict></w:r>"
        )
    )
    document.add_paragraph("tab\there").add_run().add_break()
    text = parse("x.docx", save(document)).text
    assert text == (
        "Kept inserted\n\nIn a content control\n\nAnchor\n\nBox line 1\n\nBox line 2\n\ntab\there"
    )


def test_docx_nested_table_and_vertical_merge():
    import docx

    document = docx.Document()
    outer = document.add_table(rows=2, cols=2)
    outer.cell(0, 0).text = "A"
    outer.cell(0, 1).text = "B"
    inner = outer.cell(1, 0).add_table(rows=2, cols=2)
    for row in range(2):
        for column in range(2):
            inner.cell(row, column).text = f"i{row}{column}"
    outer.cell(1, 1).text = "first"
    outer.cell(1, 1).add_paragraph("second")
    merged = document.add_table(rows=2, cols=2)
    merged.cell(0, 0).merge(merged.cell(1, 0)).text = "tall"
    merged.cell(0, 1).text = "r0"
    merged.cell(1, 1).text = "r1"
    assert parse("n.docx", save(document)).text == (
        "| A | B |\n| --- | --- |\n| i00 / i01<br>i10 / i11 | first<br>second |\n\n"
        "| tall | r0 |\n| --- | --- |\n|  | r1 |"
    )


def test_docx_empty_document():
    import docx

    assert parse("empty.docx", save(docx.Document())) == Parsed("", "docx")


# --------------------------------------------------------------------------- PPTX


def test_pptx_slides_shapes_tables_groups_and_notes(samples):
    parsed = parse("deck.pptx", samples[".pptx"])
    assert parsed == Parsed(PPTX_EXPECTED, "pptx")
    assert not parsed.editable


def test_pptx_empty_presentation():
    from pptx import Presentation

    assert parse("empty.pptx", save(Presentation())) == Parsed("", "pptx")


# --------------------------------------------------------------------------- XLSX


def test_xlsx_sheets_as_markdown_tables(samples):
    parsed = parse("book.xlsx", samples[".xlsx"])
    assert parsed == Parsed(XLSX_EXPECTED, "xlsx")
    assert not parsed.editable


def test_xlsx_row_cap(monkeypatch):
    import openpyxl

    monkeypatch.setattr(parsers, "MAX_SHEET_ROWS", 3)
    workbook = openpyxl.Workbook()
    workbook.active.title = "Big"
    workbook.active.append(["n"])
    for number in range(1, 6):
        workbook.active.append([number])
        workbook.active.append([None])  # empty rows are neither shown nor counted
    workbook.create_sheet("Small").append(["only"])
    assert parse("big.xlsx", save(workbook)).text == (
        "## Sheet: Big\n\n| n |\n| --- |\n| 1 |\n| 2 |\n... (truncated, 3 more rows)\n\n"
        "## Sheet: Small\n\n| only |\n| --- |"
    )


def test_xlsx_formula_without_cached_value_is_empty():
    import openpyxl

    workbook = openpyxl.Workbook()
    workbook.active.append(["total", "=1+1"])  # openpyxl never computes formulas
    assert parse("f.xlsx", save(workbook)).text == "## Sheet: Sheet\n\n| total |\n| --- |"


# --------------------------------------------------------------------------- HTML


def test_html_to_readable_text():
    parsed = parse("page.html", HTML)
    assert parsed == Parsed(HTML_EXPECTED, "html")
    assert not parsed.editable
    assert parse("page.HTM", HTML) == parsed


def test_html_fragment_without_title_and_unclosed_tags():
    html = b"<p>one<p>two<br/>three<li>item <a href='HTTPS://X.example/a?b=1&amp;c=2'>link</a>"
    assert (
        parse("f.html", html).text == "one\n\ntwo\nthree\n- item link (HTTPS://X.example/a?b=1&c=2)"
    )


def test_html_tables_with_omitted_end_tags_and_empty_cells():
    html = b"<table><tr><td>a<td>b<tr><td></td><td>d</td><td><p>e</p><p>f</p></td></tr></table>tail"
    assert parse("t.html", html).text == "a | b\n| d | e f\n\ntail"


def test_html_collapses_whitespace_and_blank_lines():
    html = (
        b"<div>a</div>\n\n\n<p></p><p> </p><hr><hr><p>b\n\n   c\t d</p>\n\n<p>&#x41;&#66;&amp;</p>"
    )
    assert parse("w.html", html).text == "a\n\nb c d\n\nAB&"


def test_html_tag_soup_never_raises_and_stays_tidy():
    rng = random.Random(7)
    tags = HTML_TAGS.split()
    pieces = [f"<{tag}>" for tag in tags] + [f"</{tag}>" for tag in tags]
    pieces += [
        "text",
        "  \n\n ",
        "a | b",
        "&amp;",
        "&bogus;",
        "<a href='https://x.example'>",
        "<!--c-->",
    ]
    for _ in range(300):
        soup = "".join(rng.choice(pieces) for _ in range(rng.randrange(1, 60)))
        text = parse("soup.html", soup.encode()).text
        assert "\n\n\n" not in text and text == text.strip("\n")
        assert all(line == line.rstrip() for line in text.split("\n"))


def test_html_legacy_encoding_and_garbage_never_raise():
    assert parse("l.html", "<p>café</p>".encode("latin-1")).text == "café"
    garbage = parse("g.html", bytes(range(256)) + b"<p <<< &#xZZ; </nope> <a href=>x")
    assert garbage.kind == "html" and isinstance(garbage.text, str)


# --------------------------------------------------------------------------- dispatch


def test_extension_wins_over_content_type_and_content(samples):
    assert parse("notes.txt", b"plain", "application/pdf") == Parsed("plain", "text")
    assert parse("renamed.txt", samples[".docx"]) == Parsed(None, "binary")
    assert parse("C:\\Users\\me\\Report.PDF", samples[".pdf"]).kind == "pdf"


def test_content_type_is_used_for_unknown_extensions(samples):
    assert parse("download", samples[".docx"], DOCX_TYPE).text == DOCX_EXPECTED
    assert parse("page", HTML, "Text/HTML; charset=utf-8").text == HTML_EXPECTED
    assert parse("blob.xyz", b"not a pdf", "application/pdf") == Parsed(None, "pdf")


@pytest.mark.parametrize("ext", [".pdf", ".docx", ".pptx", ".xlsx"])
def test_content_sniffing(samples, ext):
    expected = parse(f"file{ext}", samples[ext])
    assert expected.text
    assert parse("upload", samples[ext]) == expected
    assert parse("upload.tmp", samples[ext], "application/octet-stream") == expected


def test_zip_magic_alone_is_not_an_office_document():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("readme.txt", "hello")
    assert parse("archive", buffer.getvalue()) == Parsed(None, "binary")
    assert parse("broken", b"PK\x03\x04 not really a zip") == Parsed(None, "binary")


def test_derived_text_invariants(samples):
    for ext, data in samples.items():
        text = parse(f"file{ext}", data).text
        assert text and "\r" not in text and "\n\n\n" not in text
        assert text == text.strip("\n")
        assert all(line == line.rstrip() for line in text.split("\n"))


def test_accepts_bytearray_and_memoryview():
    assert parse("a.txt", bytearray(b"hi")) == Parsed("hi", "text")
    assert parse("a.html", memoryview(b"<p>hi</p>")) == Parsed("hi", "html")


# --------------------------------------------------------------------------- failures


@pytest.mark.parametrize("ext", [".pdf", ".docx", ".pptx", ".xlsx"])
def test_corrupt_input_never_raises(samples, ext, caplog):
    kind = ext[1:]
    good = samples[ext]
    wrong_format = samples[".pptx" if ext == ".docx" else ".docx"]
    payloads = [b"", b"garbage", b"%PDF-1.7\ngarbage", b"PK\x03\x04garbage", good[: len(good) // 2]]
    payloads += [good[:-40], wrong_format, bytes(range(256)) * 8]
    for payload in payloads:
        caplog.clear()
        assert parse(f"broken{ext}", payload) == Parsed(None, kind)
        assert warnings_in(caplog), "parser failures must be logged"
    # Damage that the libraries may or may not survive: either way, no exception.
    rng = random.Random(ext)
    for _ in range(25):
        start = rng.randrange(len(good))
        mangled = good[:start] + rng.randbytes(16) + good[start + 16 :]
        for payload in (mangled, good[start:], good[:start]):
            parsed = parse(f"broken{ext}", payload)
            assert parsed.kind == kind and (parsed.text is None or isinstance(parsed.text, str))


def test_random_bytes_never_raise():
    rng = random.Random(1234)
    names = ["a.pdf", "a.docx", "a.pptx", "a.xlsx", "a.html", "a.txt", "a.json", "a", "a.zzz"]
    for size in (1, 7, 64, 1024, 5000):
        data = rng.randbytes(size)
        for name in names:
            for content_type in (None, "application/pdf", "text/html", DOCX_TYPE, "x/y"):
                assert isinstance(parse(name, data, content_type), Parsed)
    assert isinstance(parse("", b"x"), Parsed)
    assert isinstance(parse(None, b"x"), Parsed)  # type: ignore[arg-type]
    assert parse("a.txt", None) == Parsed(None, "binary")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("module", "ext"),
    [("pypdf", ".pdf"), ("docx", ".docx"), ("pptx", ".pptx"), ("openpyxl", ".xlsx")],
)
def test_missing_library_degrades_gracefully(samples, module, ext, monkeypatch, caplog):
    for name in [name for name in sys.modules if name.split(".")[0] == module]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, module, None)  # makes "import <module>" raise ImportError
    assert parse(f"file{ext}", samples[ext]) == Parsed(None, ext[1:])
    assert "ModuleNotFoundError" in warnings_in(caplog)[0].getMessage()


def test_extracted_text_is_capped(monkeypatch):
    monkeypatch.setattr(parsers, "MAX_TEXT_CHARS", 200)
    html = b"".join(b"<p>paragraph number %d</p>" % number for number in range(1000))
    text = parse("big.html", html).text
    assert text.startswith("paragraph number 0\n\nparagraph number 1\n")
    assert text.endswith("\n... (truncated)")
    assert len(text) <= 200 + len("\n... (truncated)")
    assert parse("small.html", b"<p>short</p>").text == "short"


@pytest.mark.parametrize("ext", [".docx", ".pptx", ".xlsx"])
def test_oversized_archives_are_rejected(samples, ext, monkeypatch, caplog):
    monkeypatch.setattr(parsers, "MAX_ZIP_BYTES", 100)
    assert parse(f"bomb{ext}", samples[ext]) == Parsed(None, ext[1:])
    assert "unpacks to more than" in warnings_in(caplog)[0].getMessage()


# --------------------------------------------------------------------------- register_parser


def test_register_parser(registry):
    register_parser([".epub", "MOBI"], lambda data: f"  book: {data.decode()}  \r\n\r\n", "ebook")
    for name in ("novel.epub", "novel.EPUB", "dir/novel.mobi"):
        parsed = parse(name, b"contents")
        assert parsed == Parsed("  book: contents", "ebook")
        assert not parsed.editable
    assert parse("novel.azw", b"contents") == Parsed("contents", "text")  # not registered


def test_register_parser_accepts_a_single_extension_and_overrides_builtins(registry, samples):
    register_parser(".pdf", lambda data: "custom pdf", "pdf")
    assert parse("a.pdf", samples[".pdf"]) == Parsed("custom pdf", "pdf")
    assert parse("sniffed", samples[".pdf"]) == Parsed("custom pdf", "pdf")
    register_parser(".png", lambda data: "ocr text", "image")
    assert parse("a.png", b"\x89PNG") == Parsed("ocr text", "image")


def test_register_parser_failures_are_contained(registry, caplog):
    def explode(data: bytes) -> str:
        raise RuntimeError("kaboom")

    register_parser([".boom"], explode, "boom")
    register_parser([".none"], lambda data: None, "none")  # type: ignore[arg-type,return-value]
    assert parse("a.boom", b"x") == Parsed(None, "boom")
    assert "kaboom" in warnings_in(caplog)[0].getMessage()
    assert parse("a.none", b"x") == Parsed(None, "none")


def test_register_parser_text_kind_is_editable_and_exact(registry):
    register_parser([".rot"], lambda data: data.decode("ascii")[::-1], "text")
    parsed = parse("a.rot", b" \n\rcba  ")
    assert parsed == Parsed("  abc\n ", "text")  # only newlines are normalised
    assert parsed.editable


def test_register_parser_rejects_bad_arguments(registry):
    with pytest.raises(TypeError):
        register_parser([".x"], "not callable", "x")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        register_parser([".x"], lambda data: "", "")
    with pytest.raises(ValueError):
        register_parser(["."], lambda data: "", "x")


# --------------------------------------------------------------------------- guess_content_type


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("README.md", "text/markdown"),
        ("notes.MARKDOWN", "text/markdown"),
        ("a.txt", "text/plain"),
        ("a.html", "text/html"),
        ("a.csv", "text/csv"),
        ("a.json", "application/json"),
        ("a.jsonl", "application/jsonl"),
        ("a.yaml", "application/yaml"),
        ("a.yml", "application/yaml"),
        ("a.toml", "application/toml"),
        ("a.xml", "application/xml"),
        ("a.py", "text/x-python"),
        ("a.ts", "text/x-typescript"),
        ("a.pdf", "application/pdf"),
        ("a.png", "image/png"),
        ("a.docx", DOCX_TYPE),
        ("a.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
        ("a.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        ("dir.with.dots/archive.tar.gz", "application/gzip"),
        ("C:\\files\\Report.PDF", "application/pdf"),
        ("Makefile", "application/octet-stream"),
        (".gitignore", "application/octet-stream"),
        ("a.unknownext", "application/octet-stream"),
        ("", "application/octet-stream"),
    ],
)
def test_guess_content_type(name, expected):
    assert guess_content_type(name) == expected


@pytest.mark.parametrize("ext", ["rs", "go", "log", "ini", "sql", "tsx", "c", "sh", "m", "nim"])
def test_guess_content_type_treats_source_code_as_text(ext):
    # System mime.types files map several of these to unrelated binary formats.
    assert guess_content_type(f"file.{ext}").startswith("text/")
