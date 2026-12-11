from agentdocs.chunking import chunk_text


def test_empty():
    assert chunk_text("") == []
    assert chunk_text("\n\n  \n") == []


def test_short_text_is_one_chunk_with_exact_lines():
    chunks = chunk_text("alpha\nbeta\ngamma\n")
    assert len(chunks) == 1
    assert (chunks[0].start_line, chunks[0].end_line) == (1, 3)
    assert chunks[0].text == "alpha\nbeta\ngamma"


def test_line_ranges_always_point_at_the_chunk_text():
    lines = [f"line {i} " + "word " * (i % 9) for i in range(1, 400)]
    text = "\n".join(lines)
    chunks = chunk_text(text, target=300, hard_max=600, overlap=60)
    assert len(chunks) > 10
    for c in chunks:
        assert c.text == "\n".join(lines[c.start_line - 1 : c.end_line])
        assert len(c.text) <= 600
    # Every line is covered, in order, with only small overlaps.
    covered = set()
    for c in chunks:
        covered.update(range(c.start_line, c.end_line + 1))
    assert covered == set(range(1, 400))
    assert [c.ord for c in chunks] == list(range(len(chunks)))


def test_headings_start_chunks_and_build_a_trail():
    body = "\n".join("Some sentence about the topic." for _ in range(20))
    text = f"# Guide\n{body}\n## Install\n{body}\n### Linux\n{body}\n## Usage\n{body}\n"
    chunks = chunk_text(text, target=400, hard_max=800)
    by_heading = {c.heading for c in chunks}
    assert {"Guide", "Guide > Install", "Guide > Install > Linux", "Guide > Usage"} <= by_heading
    starts = [c.text.split("\n", 1)[0] for c in chunks]
    assert "## Install" in starts and "### Linux" in starts and "## Usage" in starts


def test_hash_inside_code_fence_is_not_a_heading():
    text = "# Real\n```sh\n# just a comment\necho hi\n```\nafter\n"
    (chunk,) = chunk_text(text)
    assert chunk.heading == "Real"


def test_enormous_single_line_is_split_but_keeps_its_line_number():
    text = "first\n" + "x" * 10_000 + "\nlast"
    chunks = chunk_text(text, target=1000, hard_max=2000)
    assert all(len(c.text) <= 2000 for c in chunks)
    assert sum(c.text.count("x") for c in chunks) == 10_000
    assert all(c.start_line <= 2 <= c.end_line for c in chunks)
    assert chunks[0].start_line == 1
    assert chunks[-1].end_line == 3


def test_headings_can_be_turned_off_for_code():
    text = "# setup\nimport os\n\n# main\nprint(os.name)\n"
    assert chunk_text(text)[0].heading == "setup"
    (chunk,) = chunk_text(text, headings=False)
    assert chunk.heading == "" and (chunk.start_line, chunk.end_line) == (1, 5)


def test_heading_detection_is_linear_on_hostile_lines():
    import time

    text = "\n".join("#" + " " * 2300 for _ in range(300))
    start = time.perf_counter()
    chunk_text(text)
    assert time.perf_counter() - start < 2.0  # was ~15 ms per line, quadratic in its length


def test_overlap_never_exceeds_half_a_chunk():
    text = "\n".join(f"line {i} of some text" for i in range(400))
    chunks = chunk_text(text, target=100, hard_max=200)
    assert sum(len(c.text) for c in chunks) < 2 * len(text)
    assert chunk_text("# Title   \nbody\n")[0].heading == "Title"
