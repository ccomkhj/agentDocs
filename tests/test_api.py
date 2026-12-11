from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from agentdocs.api import create_app
from agentdocs.service import Engine
from helpers import ConceptEmbedder, make_settings

LOCAL = "http://localhost"


def make_client(tmp_path, base_url=LOCAL, **settings):
    engine = Engine(make_settings(tmp_path, **settings), embedder=ConceptEmbedder())
    app = create_app(engine=engine)
    return TestClient(app, base_url=base_url, client=("127.0.0.1", 50000)), engine


@pytest.fixture
def client(tmp_path):
    c, engine = make_client(tmp_path)
    with c:
        yield c
    engine.close()


def put(client, path, body, **kw):
    return client.put(f"/v1/files/{path}", content=body, **kw)


def test_health_and_ui(client):
    assert client.get("/healthz").json()["status"] == "ok"
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "agentDocs" in page.text


def test_upload_download_roundtrip(client):
    r = put(client, "docs/hello world.md", b"# Hello\n\nrefund policy\n")
    assert r.status_code == 201
    body = r.json()
    assert body["path"] == "/docs/hello world.md" and body["kind"] == "text"
    assert body["content_type"] == "text/markdown" and body["lines"] == 3
    assert "blob_key" not in body
    assert put(client, "docs/hello world.md", b"v2").status_code == 200
    d = client.get("/v1/files/docs/hello world.md")
    assert d.content == b"v2" and d.headers["content-type"].startswith("text/markdown")
    assert "attachment" in d.headers["content-disposition"]
    assert "sandbox" in d.headers["content-security-policy"]
    assert d.headers["x-content-type-options"] == "nosniff"
    assert client.get("/v1/files/docs/missing.md").status_code == 404


def test_browse_read_and_stat(client):
    put(client, "a/one.md", b"line1\nline2\nline3\n")
    put(client, "a/b/two.txt", b"x")
    ls = client.get("/v1/ls", params={"path": "/a"}).json()
    assert [(e["name"], e["type"]) for e in ls["entries"]] == [("b", "dir"), ("one.md", "file")]
    assert client.get("/v1/ls").json()["entries"][0]["name"] == "a"
    assert client.get("/v1/ls", params={"path": "/nope"}).status_code == 404
    read = client.get("/v1/read", params={"path": "/a/one.md", "offset": 2, "limit": 1}).json()
    assert read["lines"] == ["line2"] and read["truncated"] and read["total_lines"] == 3
    assert client.get("/v1/stat", params={"path": "/a/one.md"}).json()["lines"] == 3
    files = client.get("/v1/glob", params={"pattern": "**/*.txt"}).json()["files"]
    assert [f["path"] for f in files] == ["/a/b/two.txt"]
    assert client.get("/v1/stat").status_code == 400
    assert client.get("/v1/read", params={"path": "/a/one.md", "offset": "x"}).status_code == 400


def test_search_and_grep(client):
    put(client, "pay.md", b"# Payments\nCustomers get their money back in 30 days.\n")
    put(client, "ops.md", b"Use exponential backoff.\nTODO(bob): fix\n")
    res = client.post("/v1/search", json={"query": "reimbursement", "limit": 3}).json()
    assert res["mode"] == "hybrid"
    top = res["results"][0]
    assert top["path"] == "/pay.md" and top["matched"] == ["semantic"] and top["lines"] == [1, 2]
    assert client.get("/v1/search", params={"q": "backoff", "mode": "keyword"}).json()[
        "results"][0]["path"] == "/ops.md"  # fmt: skip
    assert client.post("/v1/search", json={}).status_code == 400
    assert client.post("/v1/search", content=b"not json").status_code == 400
    g = client.post("/v1/grep", json={"pattern": r"TODO\(\w+\)", "context": 1}).json()
    assert g["matches"] == [
        {"path": "/ops.md", "line": 2, "text": "TODO(bob): fix",
         "before": ["Use exponential backoff."], "after": []}]  # fmt: skip
    assert g["used_index"] is True and g["counts"] == {"/ops.md": 1}
    assert client.post("/v1/grep", json={"pattern": "("}).status_code == 400


def test_edit_move_delete(client):
    put(client, "a.md", b"hello world")
    assert client.post("/v1/edit", json={
        "path": "/a.md", "old_string": "world", "new_string": "there"}).json()["version"] == 2  # fmt: skip
    assert client.post("/v1/move", json={"source": "/a.md", "destination": "/b/c.md"}).json() == {
        "moved": 1}  # fmt: skip
    assert client.get("/v1/files/b/c.md").content == b"hello there"
    assert client.post("/v1/move", json={"source": "/x", "destination": "/y"}).status_code == 404
    assert client.delete("/v1/files/b").status_code == 400
    assert client.delete("/v1/files/b", params={"recursive": "true"}).json() == {"deleted": 1}
    assert client.delete("/v1/files/b/c.md").status_code == 404


def test_error_shape(client):
    r = client.get("/v1/read", params={"path": "/missing.md"})
    assert r.status_code == 404
    assert r.json() == {"error": {"type": "NotFound", "message": "no such file: /missing.md"}}
    assert put(client, "../escape.txt", b"x").status_code in (400, 404)


def test_upload_size_limit(tmp_path):
    client, engine = make_client(tmp_path, max_file_mb=1)
    with client:
        assert put(client, "big.bin", b"x" * (1024 * 1024 + 10)).status_code == 413
        assert put(client, "ok.bin", b"x" * 1024).status_code == 201
    engine.close()


def test_info(client):
    put(client, "a.md", b"hello")
    info = client.get("/v1/info").json()
    assert info["files"] == 1 and info["workspace"] == "default" and info["auth"] is False
    assert info["read_only"] is False and info["admin"] is True


# ---------------------------------------------------------------- auth
def test_open_mode_only_answers_localhost(tmp_path):
    client, engine = make_client(tmp_path, base_url="http://docs.example.com")
    with client:
        r = client.get("/v1/info")
        assert r.status_code == 403 and "localhost" in r.json()["error"]["message"]
        assert client.post("/mcp", json={}).status_code == 403
        assert client.get("/healthz").status_code == 200
    engine.close()
    client, engine = make_client(tmp_path / "2", base_url="http://docs.example.com",
                                 allowed_hosts=["docs.example.com"])  # fmt: skip
    with client:
        assert client.get("/v1/info").status_code == 200
    engine.close()


def test_root_key(tmp_path):
    client, engine = make_client(tmp_path, base_url="https://docs.example.com", api_key="s3cret")
    with client:
        r = client.get("/v1/info")
        assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
        assert client.get("/v1/info", headers={"Authorization": "Bearer wrong"}).status_code == 401
        ok = {"Authorization": "Bearer s3cret"}
        info = client.get("/v1/info", headers=ok).json()
        assert info["auth"] is True and info["admin"] is True
        assert client.get("/v1/info", params={"api_key": "s3cret"}).status_code == 200
        # The root key may address any workspace.
        put(client, "a.md", b"in team x", headers={**ok, "X-AgentDocs-Workspace": "team-x"})
        assert client.get("/v1/ls", headers=ok).json()["entries"] == []
        assert client.get("/v1/ls", headers=ok, params={"workspace": "team-x"}).json()[
            "entries"][0]["name"] == "a.md"  # fmt: skip
        assert client.get("/v1/info", headers={**ok, "X-AgentDocs-Workspace": "Bad Name"}
                          ).status_code == 400  # fmt: skip
    engine.close()


def test_workspace_keys(tmp_path):
    client, engine = make_client(tmp_path, base_url="https://docs.example.com", api_key="root")
    root = {"Authorization": "Bearer root"}
    with client:
        rw = client.post("/v1/keys", headers=root, json={"name": "a", "workspace": "team-a"}).json()
        ro = client.post("/v1/keys", headers=root, json={
            "name": "a-ro", "workspace": "team-a", "read_only": True}).json()  # fmt: skip
        assert rw["token"].startswith("ad_") and rw["workspace"] == "team-a"
        a = {"Authorization": f"Bearer {rw['token']}"}
        a_ro = {"Authorization": f"Bearer {ro['token']}"}

        assert put(client, "plan.md", b"team a plan", headers=a).status_code == 201
        info = client.get("/v1/info", headers=a).json()
        assert info["workspace"] == "team-a" and info["admin"] is False

        # Read-only keys can search and read, not write.
        assert client.get("/v1/read", headers=a_ro, params={"path": "/plan.md"}).status_code == 200
        assert client.get("/v1/info", headers=a_ro).json()["read_only"] is True
        assert put(client, "x.md", b"x", headers=a_ro).status_code == 403
        assert client.delete("/v1/files/plan.md", headers=a_ro).status_code == 403

        # Keys cannot leave their workspace or manage keys.
        assert client.get("/v1/ls", headers={**a, "X-AgentDocs-Workspace": "team-b"}
                          ).status_code == 403  # fmt: skip
        assert client.get("/v1/keys", headers=a).status_code == 403
        assert client.get("/v1/ls", headers=root).json()["entries"] == []  # default ws is empty

        listed = client.get("/v1/keys", headers=root).json()["keys"]
        assert {k["name"] for k in listed} == {"a", "a-ro"} and "token" not in listed[0]
        assert client.delete(f"/v1/keys/{rw['id']}", headers=root).json() == {"deleted": True}
        assert client.get("/v1/info", headers=a).status_code == 401
    engine.close()


def test_creating_a_key_closes_open_mode(tmp_path):
    from agentdocs.auth import Authenticator

    client, engine = make_client(tmp_path)
    with client:
        assert client.get("/v1/info").status_code == 200
        _, token = Authenticator(engine.index).create_key("k")
        assert client.get("/v1/info").status_code == 401
        assert client.get("/v1/info", headers={"Authorization": f"Bearer {token}"}).json()[
            "admin"] is False  # fmt: skip
    engine.close()


def test_global_read_only(tmp_path):
    client, engine = make_client(tmp_path, read_only=True)
    with client:
        assert put(client, "a.md", b"x").status_code == 403
        assert client.get("/v1/info").json()["read_only"] is True
    engine.close()


def test_cors_is_opt_in(tmp_path):
    client, engine = make_client(tmp_path)
    with client:
        r = client.get("/v1/info", headers={"Origin": "https://app.example.com"})
        assert "access-control-allow-origin" not in r.headers
    engine.close()
    client, engine = make_client(tmp_path / "2", cors_origins=["https://app.example.com"])
    with client:
        r = client.get("/v1/info", headers={"Origin": "https://app.example.com"})
        assert r.headers["access-control-allow-origin"] == "https://app.example.com"
    engine.close()


# ---------------------------------------------------------------- hardening
def test_open_mode_needs_a_local_client_not_just_a_local_host_header(tmp_path):
    def app_and_engine(sub):
        engine = Engine(make_settings(tmp_path / sub), embedder=ConceptEmbedder())
        return create_app(engine=engine), engine

    # A remote machine can send any Host header it likes.
    app, engine = app_and_engine("remote")
    with TestClient(app, base_url=LOCAL, client=("203.0.113.7", 40000)) as remote:
        r = remote.get("/v1/info")
        assert r.status_code == 403 and "this machine" in r.json()["error"]["message"]
        assert remote.put("/v1/files/pwned.txt", content=b"x").status_code == 403
        assert remote.post("/mcp", json={}).status_code == 403
    engine.close()
    app, engine = app_and_engine("local")
    with TestClient(app, base_url=LOCAL, client=("127.0.0.1", 40000)) as local:
        assert local.get("/v1/info").status_code == 200
        for forged in ("localhost:evil.example", "localhost@evil.example", "evil.example"):
            assert local.get("/v1/info", headers={"host": forged}).status_code == 403
        assert local.get("/v1/info", headers={"host": "[::1]:8321"}).status_code == 200
    engine.close()


def test_other_origins_cannot_write(tmp_path):
    """A web page must not be able to make a visitor's browser change the drive."""
    client, engine = make_client(tmp_path)
    with client:
        put(client, "a.txt", b"hello")
        evil = {"origin": "https://evil.example", "content-type": "text/plain"}
        body = '{"source": "/a.txt", "destination": "/b.txt"}'
        assert client.post("/v1/move", content=body, headers=evil).status_code == 403
        assert client.post("/v1/keys", content='{"name": "x"}', headers=evil).status_code == 403
        assert client.post("/mcp", json={}, headers={"origin": "null"}).status_code == 403
        assert client.get("/v1/info").json()["auth"] is False  # no key was created
        # The web UI itself (same origin) and non-browser clients are unaffected.
        same = {"origin": "http://localhost"}
        assert client.post("/v1/move", content=body, headers=same).status_code == 200
    engine.close()
    client, engine = make_client(tmp_path / "2", cors_origins=["https://app.example"])
    with client:
        ok = {"origin": "https://app.example"}
        assert put(client, "a.txt", b"hello", headers=ok).status_code == 201
    engine.close()


@pytest.mark.parametrize(
    ("method", "url", "body", "status"),
    [
        ("POST", "/v1/search", {"query": 123}, 400),
        ("POST", "/v1/search", {"query": "x", "limit": "abc"}, 400),
        ("POST", "/v1/search", '{"query": "x", "limit": 1e999}', 400),
        ("POST", "/v1/search", {"query": "x", "path": ["/a"]}, 400),
        ("POST", "/v1/grep", {"pattern": "x", "glob": "{a,{b}"}, 400),
        ("POST", "/v1/grep", {"pattern": "a{5000000}"}, 400),
        ("GET", "/v1/glob?pattern=[z-a]", None, 400),
        ("GET", "/v1/glob?pattern=[!]", None, 400),
        ("GET", "/v1/search?q=x&glob=[z-a]", None, 400),
        ("GET", "/v1/info?api_key=%E2%82%AC", None, 401),
        ("GET", "/v1/info?workspace=%E2%82%AC", None, 400),
        ("GET", "/v1/info?workspace=default%0A", None, 400),
        ("GET", "/v1/read?path=/a.txt&offset=x", None, 400),
    ],
)
def test_bad_input_is_a_client_error_with_a_json_body(client, method, url, body, status):
    put(client, "a.txt", b"hello")
    if isinstance(body, str):
        r = client.request(method, url, content=body)
    else:
        r = client.request(method, url, json=body) if body else client.request(method, url)
    assert r.status_code == status, r.text
    assert r.json()["error"]["message"]


def test_json_bodies_are_size_limited(client):
    big = b'{"query": "' + b"x" * (9 * 1024 * 1024) + b'"}'
    r = client.post("/v1/search", content=big)
    assert r.status_code == 413 and "8 MB" in r.json()["error"]["message"]


def test_unexpected_errors_do_not_leak_details(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(client.app.state.engine.index, "stats", boom)
    r = client.get("/v1/info")
    assert r.status_code == 500 and r.json()["error"]["type"] == "InternalError"
    assert "secret" not in r.text


def test_query_key_overrides_a_non_bearer_header_for_mcp_too(tmp_path):
    client, engine = make_client(tmp_path, api_key="root-secret")
    with client:
        call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "ls", "arguments": {}}}  # fmt: skip
        r = client.post(
            "/mcp?api_key=root-secret", json=call,
            headers={"authorization": "Basic Zm9vOmJhcg==",
                     "accept": "application/json, text/event-stream"},
        )  # fmt: skip
        assert r.status_code == 200 and r.json()["result"]["isError"] is False
    engine.close()
