from __future__ import annotations

import socket
import threading
import time

import anyio
import pytest
from mcp import Client

from agentdocs.api import create_app
from agentdocs.mcp_server import build_mcp
from agentdocs.service import Engine
from helpers import ConceptEmbedder, make_settings

READ_TOOLS = ["search", "grep", "glob", "ls", "read"]
WRITE_TOOLS = ["write", "edit", "move", "delete"]


def call_all(server_or_transport, calls):
    """Run `[(tool, args), ...]` against a server; return `[(text, is_error), ...]`."""

    async def main():
        out = []
        async with Client(server_or_transport) as client:
            for name, args in calls:
                res = await client.call_tool(name, args)
                out.append(("\n".join(c.text for c in res.content), bool(res.is_error)))
        return out

    return anyio.run(main)


def call(drive, name, **args):
    ((text, is_error),) = call_all(build_mcp(lambda headers: drive), [(name, args)])
    assert not is_error, text
    return text


def test_tool_listing_and_schemas(corpus):
    async def main():
        async with Client(build_mcp(lambda headers: corpus)) as client:
            return client.instructions, (await client.list_tools()).tools

    instructions, tools = anyio.run(main)
    assert "search" in instructions and "grep" in instructions
    assert [t.name for t in tools] == READ_TOOLS + WRITE_TOOLS
    by_name = {t.name: t for t in tools}
    for name in READ_TOOLS:
        assert by_name[name].annotations.read_only_hint is True
    assert by_name["delete"].annotations.destructive_hint is True
    search = by_name["search"].input_schema
    assert search["required"] == ["query"]
    assert set(search["properties"]) == {"query", "path", "glob", "mode", "limit"}
    assert search["properties"]["mode"]["enum"] == ["hybrid", "keyword", "semantic"]
    for tool in tools:  # every tool and parameter is documented; no internals leak
        assert tool.description and len(tool.description) > 30
        assert "drive" not in tool.input_schema["properties"]
        assert "ctx" not in tool.input_schema["properties"]
        for prop in tool.input_schema["properties"].values():
            assert prop.get("description"), tool.name


def test_read_only_server_hides_write_tools(corpus):
    async def main():
        async with Client(build_mcp(lambda headers: corpus, read_only=True)) as client:
            return [t.name for t in (await client.list_tools()).tools]

    assert anyio.run(main) == READ_TOOLS


def test_search_output(corpus):
    text = call(corpus, "search", query="reimbursement")
    assert text.startswith("1 passage for 'reimbursement' (hybrid search)")
    assert "[1] /handbook/payments.md:1-8  (score 0.50, semantic)  § Payments\n# Payments" in text
    assert "money back within 30 days" in text
    assert "No results" in call(corpus, "search", query="zzzqqq", mode="keyword")
    by_name = call(corpus, "search", query="logo", mode="keyword")
    assert "/assets/logo.png  (score" in by_name and "matched on file name" in by_name


def test_grep_output_modes(corpus):
    text = call(corpus, "grep", pattern="RetryError", context=1)
    assert text == (
        "/src/retry_client.py\n"
        "3-\n4:class RetryError(Exception):\n5-    pass\n"
        "--\n"
        "13-            time.sleep(2 ** i)\n14:    raise RetryError('gave up')"
    )
    files = call(
        corpus, "grep", pattern="retry", ignore_case=True, output_mode="files_with_matches"
    )
    assert files.split("\n") == ["/handbook/reliability.md", "/src/retry_client.py"]
    counts = call(corpus, "grep", pattern="retry", ignore_case=True, output_mode="count")
    assert counts.split("\n") == ["/handbook/reliability.md:1", "/src/retry_client.py:3"]
    assert (
        call(corpus, "grep", pattern="nothing matches this")
        == "No matches for /nothing matches this/."
    )
    limited = call(corpus, "grep", pattern=".", limit=2)
    assert limited.count("\n") == 3 and "results truncated" in limited


def test_adjacent_grep_matches_merge_their_context(drive):
    drive.write("/a.txt", "one\nhit A\nhit B\nfour\nfive\nsix\nhit C\n")
    assert call(drive, "grep", pattern="hit", context=1) == (
        "/a.txt\n1-one\n2:hit A\n3:hit B\n4-four\n--\n6-six\n7:hit C"
    )


def test_glob_ls_read_output(corpus):
    assert call(corpus, "glob", pattern="**/*.py").startswith("/src/retry_client.py  (")
    assert "No files match" in call(corpus, "glob", pattern="*.zip")
    ls = call(corpus, "ls", path="/handbook").split("\n")
    assert ls[0].startswith("security/  (1 file, ")
    assert ls[1].startswith("payments.md  (text, ") and "8 lines" in ls[1]
    assert call(corpus.engine.drive("empty"), "ls").startswith("The drive is empty")
    read = call(corpus, "read", path="/handbook/payments.md", offset=3, limit=2)
    assert read == (
        "/handbook/payments.md (text, lines 3-4 of 8)\n"
        "3\t## Refund policy\n"
        "4\tCustomers can get their money back within 30 days.\n"
        "(file continues: read with offset=5)"
    )
    assert "past the end" in call(corpus, "read", path="/handbook/payments.md", offset=99)


def test_write_edit_move_delete(drive):
    assert call(drive, "write", path="/n/a.md", content="alpha\nbeta\n") == (
        "Created /n/a.md (11 B, 2 lines)."
    )
    assert call(drive, "write", path="/n/a.md", content="alpha\nbeta\ngamma\n").startswith(
        "Overwrote"
    )
    assert call(drive, "edit", path="/n/a.md", old_string="beta", new_string="BETA") == (
        "Edited /n/a.md (now 3 lines)."
    )
    assert "BETA" in call(drive, "read", path="/n/a.md")
    assert call(drive, "move", source="/n", destination="/m") == "Moved /n -> /m."
    assert call(drive, "delete", path="/m/a.md") == "Deleted /m/a.md."
    assert drive.ls("/") == []


def test_errors_are_tool_errors_with_actionable_text(corpus):
    server = build_mcp(lambda headers: corpus)
    results = call_all(server, [
        ("read", {"path": "/payments.md"}),
        ("read", {"path": "/assets/logo.png"}),
        ("grep", {"pattern": "(unclosed"}),
        ("edit", {"path": "/notes/pets.txt", "old_string": "dog", "new_string": "x"}),
        ("delete", {"path": "/handbook"}),
        ("search", {"query": "x", "limit": 0}),
    ])  # fmt: skip
    assert all(is_error for _, is_error in results)
    texts = [t for t, _ in results]
    assert "Did you mean: /handbook/payments.md" in texts[0]
    assert "no text content" in texts[1]
    assert "invalid regex" in texts[2]
    assert "not found" in texts[3]
    assert "recursive" in texts[4]


def test_read_only_drive_rejects_writes(corpus):
    ro = corpus.engine.drive(read_only=True)
    ((text, is_error),) = call_all(
        build_mcp(lambda headers: ro), [("write", {"path": "/x.md", "content": "x"})]
    )
    assert is_error and "read-only" in text


# ---------------------------------------------------------------- over HTTP
@pytest.fixture
def http_server(tmp_path):
    """A real server on a free port with a root key and one workspace key."""
    import uvicorn

    from agentdocs.auth import Authenticator

    engine = Engine(make_settings(tmp_path, api_key="root-key"), embedder=ConceptEmbedder())
    _, team_token = Authenticator(engine.index).create_key("team", "team-a")
    engine.drive("default").write("/root.md", "only in the default workspace")
    engine.drive("team-a").write("/team.md", "only for team a: refund handling")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(create_app(engine=engine), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.02)
    yield f"http://127.0.0.1:{port}/mcp", team_token
    server.should_exit = True
    thread.join(timeout=10)
    engine.close()


def http_call(url, calls, headers=None):
    import httpx2
    from mcp.client.streamable_http import streamable_http_client

    async def main():
        async with httpx2.AsyncClient(headers=headers or {}) as http:
            out = []
            async with Client(streamable_http_client(url, http_client=http)) as client:
                for name, args in calls:
                    res = await client.call_tool(name, args)
                    out.append(("\n".join(c.text for c in res.content), bool(res.is_error)))
            return out

    return anyio.run(main)


def test_http_transport_with_workspace_scoped_keys(http_server):
    url, team_token = http_server
    team = {"Authorization": f"Bearer {team_token}"}
    (ls, _), (search, _) = http_call(
        url, [("ls", {}), ("search", {"query": "reimbursement"})], team
    )
    assert ls.startswith("team.md") and "root.md" not in ls
    assert "/team.md:1-1" in search

    ((ls, _),) = http_call(url, [("ls", {})], {"Authorization": "Bearer root-key"})
    assert ls.startswith("root.md")
    # The root key can pick a workspace; clients that cannot send headers use the URL.
    ((ls, _),) = http_call(f"{url}?api_key=root-key&workspace=team-a", [("ls", {})])
    assert ls.startswith("team.md")
    ((ls, _),) = http_call(f"{url}?api_key={team_token}", [("ls", {})])
    assert ls.startswith("team.md")


def test_http_transport_writes_then_searches(http_server):
    url, team_token = http_server
    results = http_call(
        url,
        [
            (
                "write",
                {"path": "/notes/cars.md", "content": "# Fleet\nEvery automobile is leased.\n"},
            ),
            ("search", {"query": "vehicle"}),
            ("grep", {"pattern": "auto\\w+"}),
        ],
        {"Authorization": f"Bearer {team_token}"},
    )
    assert [e for _, e in results] == [False, False, False]
    assert "/notes/cars.md:1-2" in results[1][0]
    assert "2:Every automobile is leased." in results[2][0]


def test_http_transport_rejects_missing_or_bad_keys(http_server):
    import httpx2

    url, _ = http_server
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    hdrs = {"Accept": "application/json, text/event-stream"}
    assert httpx2.post(url, json=body, headers=hdrs).status_code == 401
    bad = httpx2.post(url, json=body, headers={**hdrs, "Authorization": "Bearer nope"})
    assert bad.status_code == 401 and bad.headers["www-authenticate"] == "Bearer"


def test_stdio_transport(tmp_path):
    """`agentdocs mcp` speaks MCP over stdio (how Claude Desktop launches it)."""
    import os
    import sys

    from mcp import StdioServerParameters

    env = {**os.environ, "AGENTDOCS_DATA_DIR": str(tmp_path / "data"),
           "AGENTDOCS_EMBEDDINGS": "hash"}  # fmt: skip
    for var in ("AGENTDOCS_URL", "AGENTDOCS_API_KEY", "AGENTDOCS_WORKSPACE"):
        env.pop(var, None)
    params = StdioServerParameters(command=sys.executable, args=["-m", "agentdocs", "mcp"], env=env)
    results = call_all(params, [
        ("write", {"path": "/hello.md", "content": "# Hello\nstdio works\n"}),
        ("grep", {"pattern": "stdio \\w+"}),
        ("search", {"query": "hello"}),
    ])  # fmt: skip
    assert [is_error for _, is_error in results] == [False, False, False]
    assert results[1][0] == "/hello.md\n2:stdio works"
    assert "/hello.md:1-2" in results[2][0]
