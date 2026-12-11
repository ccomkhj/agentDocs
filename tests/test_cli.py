from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from agentdocs.cli import main


@pytest.fixture
def cli(tmp_path, monkeypatch):
    for var in ("AGENTDOCS_URL", "AGENTDOCS_API_KEY", "AGENTDOCS_WORKSPACE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AGENTDOCS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AGENTDOCS_EMBEDDINGS", "hash")
    runner = CliRunner()

    def run(*args, ok=True):
        result = runner.invoke(main, [str(a) for a in args], catch_exceptions=False)
        if ok:
            assert result.exit_code == 0, result.output
        return result

    return run


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "handbook"
    (root / "eng").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / "node_modules" / "pkg").mkdir(parents=True)
    (root / "readme.md").write_text("# Handbook\nWelcome to the team.\n")
    (root / "eng" / "oncall.md").write_text("# On-call\nPage the secondary after 15 minutes.\n")
    (root / ".git" / "config").write_text("[core]")
    (root / ".env").write_text("SECRET=1")
    (root / "node_modules" / "pkg" / "index.js").write_text("module.exports = 1")
    return root


def test_add_is_recursive_incremental_and_skips_junk(cli, tree):
    out = cli("add", tree).output
    assert "+ /handbook/readme.md" in out and "+ /handbook/eng/oncall.md" in out
    assert "2 added, 0 unchanged" in out
    assert ".git" not in out and "node_modules" not in out and ".env" not in out
    assert "0 added, 2 unchanged" in cli("add", tree).output
    (tree / "readme.md").write_text("# Handbook\nChanged.\n")
    assert "1 added, 1 unchanged" in cli("add", tree).output
    assert "2 added" in cli("add", tree, "--force").output


def test_add_single_file_with_destination(cli, tree):
    out = cli("add", tree / "readme.md", "--to", "/docs").output
    assert "+ /docs/readme.md" in out
    assert "readme.md" in cli("ls", "/docs").output


def test_search_grep_ls_cat(cli, tree):
    cli("add", tree)
    out = cli("search", "page the secondary", "--mode", "keyword").output
    assert "/handbook/eng/oncall.md:1-2" in out and "keyword" in out
    data = json.loads(cli("search", "secondary", "--json").output)
    assert data["results"][0]["path"] == "/handbook/eng/oncall.md"
    assert cli("grep", r"after \d+ minutes").output.strip() == (
        "/handbook/eng/oncall.md:2:Page the secondary after 15 minutes."
    )
    assert cli("grep", "-l", "-i", "handbook").output.strip() == "/handbook/readme.md"
    assert cli("grep", "no such thing", ok=False).exit_code == 1
    ls = cli("ls", "/handbook").output
    assert "eng/  1 files" in ls and "readme.md  (text, " in ls
    assert cli("cat", "/handbook/readme.md").output == "# Handbook\nWelcome to the team.\n"
    assert cli("cat", "/handbook/readme.md", "--offset", "2", "--limit", "1").output == (
        "Welcome to the team.\n"
    )


def test_mv_rm_info(cli, tree):
    cli("add", tree)
    assert "moved 2 files" in cli("mv", "/handbook", "/wiki").output
    assert "deleted 1 file" in cli("rm", "/wiki/readme.md").output
    assert cli("rm", "/wiki", ok=False).exit_code == 1
    assert "deleted 1 file" in cli("rm", "-r", "/wiki").output
    info = json.loads(cli("info").output)
    assert info["files"] == 0 and info["embeddings"] == "hash:256"


def test_errors_are_clean_messages(cli):
    result = cli("cat", "/missing.md", ok=False)
    assert result.exit_code == 1 and "Error: no such file: /missing.md" in result.output
    assert "Traceback" not in result.output


def test_workspaces(cli, tree):
    cli("--workspace", "team-a", "add", tree)
    assert cli("ls", "/").output == ""
    assert "handbook/" in cli("-w", "team-a", "ls", "/").output


def test_keys(cli):
    out = cli("keys", "create", "ci-bot", "-w", "team-a", "--read-only").output
    assert "workspace: team-a" in out and "read-only: True" in out and "token:     ad_" in out
    key_id = out.split("id:")[1].split()[0]
    listed = cli("keys", "list").output
    assert key_id in listed and "ci-bot" in listed and "read-only" in listed and "ad_" not in listed
    assert "revoked" in cli("keys", "revoke", key_id).output
    assert cli("keys", "revoke", key_id, ok=False).exit_code == 1
    assert cli("keys", "list").output == ""


def test_reindex(cli, tree):
    cli("add", tree)
    assert "reindexed 2 files" in cli("reindex").output


def test_remote_mode_talks_to_a_server(cli, tree, tmp_path):
    """`--url` routes every file command through the REST API."""
    import socket
    import threading
    import time

    import uvicorn

    from agentdocs.api import create_app
    from agentdocs.service import Engine
    from helpers import make_settings

    engine = Engine(make_settings(tmp_path / "server", api_key="k"), embedder=None)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(create_app(engine=engine), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    try:
        url = f"http://127.0.0.1:{port}"
        denied = cli("--url", url, "ls", ok=False)
        assert denied.exit_code == 1 and "missing API key" in denied.output
        remote = ("--url", url, "--api-key", "k")
        assert "2 added" in cli(*remote, "add", tree).output
        assert "0 added, 2 unchanged" in cli(*remote, "add", tree).output
        assert engine.drive().exists("/handbook/eng/oncall.md")
        assert "/handbook/eng/oncall.md:2:" in cli(*remote, "grep", "secondary").output
        assert "oncall.md" in cli(*remote, "search", "on-call paging", "-m", "keyword").output
        assert cli(*remote, "cat", "/handbook/readme.md").output.startswith("# Handbook")
        assert "moved 2" in cli(*remote, "mv", "/handbook", "/h2").output
        assert "deleted 2" in cli(*remote, "rm", "-r", "/h2").output
        assert cli("ls").output == ""  # the local drive was never touched
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        engine.close()


def test_api_key_flag_becomes_the_servers_root_key(tmp_path, monkeypatch):
    from agentdocs.cli import _Context

    monkeypatch.delenv("AGENTDOCS_API_KEY", raising=False)
    ctx = _Context(str(tmp_path), None, "s3cret", None, "none")
    assert ctx.settings.api_key == "s3cret" and ctx.api_key == "s3cret"


def test_bad_configuration_is_a_clean_message(cli, monkeypatch):
    monkeypatch.setenv("AGENTDOCS_WORKERS", "abc")
    r = cli("info", ok=False)
    assert r.exit_code == 2 and "AGENTDOCS_WORKERS must be a number" in r.output
    monkeypatch.delenv("AGENTDOCS_WORKERS")
    r = cli("--embeddings", "bogus", "info", ok=False)
    assert r.exit_code == 2 and "unknown embeddings provider" in r.output


def test_add_reports_unstorable_names_and_carries_on(cli, tmp_path):
    root = tmp_path / "odd"
    root.mkdir()
    (root / "ok.txt").write_text("fine")
    (root / "bad\x1bname.txt").write_text("escape in the name")
    r = cli("add", root, ok=False)
    assert "1 added" in r.output and "1 failed" in r.output
