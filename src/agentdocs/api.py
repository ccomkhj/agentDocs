"""The HTTP server: REST API under `/v1`, MCP at `/mcp`, web UI at `/`.

One ASGI app, stateless apart from the index and blob store, so it scales by
running more replicas behind a load balancer.
"""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Mapping
from importlib import resources
from urllib.parse import parse_qs, quote

from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route

from . import __version__
from .auth import Authenticator, Principal, bearer_token
from .client import LocalClient
from .config import Settings
from .errors import AgentDocsError, InvalidRequest, PermissionDenied, TooLarge
from .mcp_server import build_mcp
from .service import Drive, Engine

log = logging.getLogger(__name__)

WORKSPACE_HEADER = "x-agentdocs-workspace"
_LOCAL_HOSTS = ("127.0.0.1", "localhost", "[::1]")


def _error(status: int, kind: str, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse(
        {"error": {"type": kind, "message": message}}, status_code=status, headers=headers
    )


def _host_allowed(host: str | None, extra: list[str]) -> bool:
    if "*" in extra:
        return True
    name = (host or "").lower()
    bare = name.rsplit(":", 1)[0] if not name.endswith("]") else name
    return bare in _LOCAL_HOSTS or name in extra or bare in extra


class AuthMiddleware:
    """Authenticates `/v1` and `/mcp` requests and attaches the caller's principal.

    Accepts `Authorization: Bearer <key>` or, for MCP clients that cannot set
    headers, an `?api_key=<key>` query parameter.
    """

    def __init__(self, app, auth: Authenticator, allowed_hosts: list[str]):
        self.app, self.auth, self.allowed_hosts = app, auth, allowed_hosts

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] != "http" or not (path.startswith("/v1/") or path.startswith("/mcp")):
            return await self.app(scope, receive, send)
        if scope["method"] == "OPTIONS":  # CORS preflight carries no credentials
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
        token = bearer_token(headers.get("authorization"))
        if token is None and query.get("api_key"):
            token = query["api_key"][0]
            # Downstream (the MCP tools) reads the header, so mirror it there.
            scope["headers"] = [
                *scope["headers"], (b"authorization", f"Bearer {token}".encode("latin-1"))
            ]  # fmt: skip
        workspace = headers.get(WORKSPACE_HEADER) or (query.get("workspace") or [None])[0]
        if workspace and WORKSPACE_HEADER not in headers:
            scope["headers"] = [
                *scope["headers"], (WORKSPACE_HEADER.encode(), workspace.encode("latin-1"))
            ]  # fmt: skip
        try:
            # Blocking (may hit the database), so keep it off the event loop.
            principal = await run_in_threadpool(self.auth.authenticate, token, workspace)
            if token is None and not _host_allowed(headers.get("host"), self.allowed_hosts):
                # Open mode is for local use: refuse anything not addressed to
                # localhost (this also defeats DNS-rebinding attacks).
                raise PermissionDenied(
                    "no API key is configured, so only requests to localhost are served. "
                    "Set AGENTDOCS_API_KEY (recommended) or AGENTDOCS_ALLOWED_HOSTS."
                )
        except AgentDocsError as e:
            extra = {"WWW-Authenticate": "Bearer"} if e.status == 401 else None
            response = _error(e.status, type(e).__name__, str(e), extra)
            return await response(scope, receive, send)
        scope.setdefault("state", {})["principal"] = principal
        await self.app(scope, receive, send)


def create_app(settings: Settings | None = None, engine: Engine | None = None) -> Starlette:
    """Build the ASGI application."""
    settings = settings or (engine.settings if engine else Settings.from_env())
    owns_engine = engine is None
    engine = engine or Engine(settings)
    auth = Authenticator(engine.index, settings.api_key)

    def drive_for(principal: Principal) -> Drive:
        return engine.drive(principal.workspace, read_only=principal.read_only)

    def resolve_mcp(headers: Mapping[str, str] | None) -> Drive:
        headers = headers or {}
        principal = auth.authenticate(
            bearer_token(headers.get("authorization")), headers.get(WORKSPACE_HEADER)
        )
        return drive_for(principal)

    mcp = build_mcp(resolve_mcp, read_only=settings.read_only)
    # Our middleware already enforces the localhost rule in open mode, and API
    # keys make DNS rebinding moot, so the SDK's own host check is redundant.
    mcp_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        max_request_body_size=settings.max_file_mb * 1024 * 1024,
    )

    # -- helpers -------------------------------------------------------------
    def endpoint(fn, *, admin: bool = False):
        """Wrap `fn(drive, request, params) -> JSON-able | Response` as a route handler."""

        async def handler(request: Request) -> Response:
            principal: Principal = request.state.principal
            try:
                if admin and not principal.admin:
                    raise PermissionDenied("this endpoint needs the root API key")
                params: dict = dict(request.query_params)
                if request.method == "POST":
                    body = await request.body()
                    if body:
                        try:
                            data = json.loads(body)
                        except ValueError:
                            raise InvalidRequest("request body must be JSON") from None
                        if not isinstance(data, dict):
                            raise InvalidRequest("request body must be a JSON object")
                        params.update(data)
                result = await run_in_threadpool(fn, drive_for(principal), request, params)
            except AgentDocsError as e:
                return _error(e.status, type(e).__name__, str(e))
            except (TypeError, ValueError) as e:
                return _error(400, "InvalidRequest", str(e))
            return result if isinstance(result, Response) else JSONResponse(result)

        return handler

    def need(params: dict, name: str, *aliases: str) -> str:
        for key in (name, *aliases):
            if params.get(key) not in (None, ""):
                return params[key]
        raise InvalidRequest(f"missing required parameter: {name}")

    def flag(value) -> bool:
        return value is True or str(value).lower() in ("1", "true", "yes", "on")

    # -- endpoints -----------------------------------------------------------
    def info(drive: Drive, request: Request, p: dict):
        principal: Principal = request.state.principal
        return {**LocalClient(drive).info(), "admin": principal.admin, "auth": not auth.open}

    def ls(drive: Drive, request: Request, p: dict):
        return LocalClient(drive).ls(p.get("path") or "/")

    def glob(drive: Drive, request: Request, p: dict):
        return LocalClient(drive).glob(
            need(p, "pattern"), p.get("path") or "/", int(p.get("limit") or 1000)
        )

    def stat(drive: Drive, request: Request, p: dict):
        return LocalClient(drive).stat(need(p, "path"))

    def read(drive: Drive, request: Request, p: dict):
        return LocalClient(drive).read(
            need(p, "path"), int(p.get("offset") or 1), int(p["limit"]) if p.get("limit") else None
        )

    def search(drive: Drive, request: Request, p: dict):
        return LocalClient(drive).search(
            need(p, "query", "q"), path=p.get("path"), glob=p.get("glob"),
            mode=p.get("mode") or "hybrid", limit=int(p.get("limit") or 10),
        )  # fmt: skip

    def grep(drive: Drive, request: Request, p: dict):
        return LocalClient(drive).grep(
            need(p, "pattern"), path=p.get("path"), glob=p.get("glob"),
            ignore_case=flag(p.get("ignore_case")), context=int(p.get("context") or 0),
            limit=int(p.get("limit") or 100), files_only=flag(p.get("files_only")),
        )  # fmt: skip

    def move(drive: Drive, request: Request, p: dict):
        return LocalClient(drive).move(need(p, "source", "src"), need(p, "destination", "dst"))

    def edit(drive: Drive, request: Request, p: dict):
        return LocalClient(drive).edit(
            need(p, "path"), need(p, "old_string"), p.get("new_string") or "",
            replace_all=flag(p.get("replace_all")),
        )  # fmt: skip

    def download(drive: Drive, request: Request, p: dict):
        rec, chunks = drive.download(request.path_params["path"])
        name = quote(rec.path.rsplit("/", 1)[-1])
        disposition = "inline" if flag(p.get("inline")) else "attachment"
        return StreamingResponse(
            iterate_in_threadpool(chunks),
            media_type=rec.content_type,
            headers={
                "Content-Length": str(rec.size),
                "Content-Disposition": f"{disposition}; filename*=UTF-8''{name}",
                "ETag": f'"{rec.sha256}"',
                "X-Content-Type-Options": "nosniff",
                # Uploaded HTML/SVG must never run with this origin's privileges.
                "Content-Security-Policy": "sandbox; default-src 'none'",
            },
        )

    def delete(drive: Drive, request: Request, p: dict):
        count = drive.delete(request.path_params["path"], recursive=flag(p.get("recursive")))
        return {"deleted": count}

    async def upload(request: Request) -> Response:
        principal: Principal = request.state.principal
        limit = settings.max_file_mb * 1024 * 1024
        try:
            declared = int(request.headers.get("content-length") or 0)
            if declared > limit:
                raise TooLarge(f"file exceeds the {settings.max_file_mb} MB limit")
            data = bytearray()
            async for chunk in request.stream():
                data += chunk
                if len(data) > limit:
                    raise TooLarge(f"file exceeds the {settings.max_file_mb} MB limit")
            drive = drive_for(principal)
            wait = request.query_params.get("wait", "true").lower() not in ("0", "false", "no")
            rec = await run_in_threadpool(
                drive.put, request.path_params["path"], bytes(data),
                content_type=request.headers.get("content-type"), wait=wait,
            )  # fmt: skip
        except AgentDocsError as e:
            return _error(e.status, type(e).__name__, str(e))
        return JSONResponse(rec.public(), status_code=201 if rec.version == 1 else 200)

    def list_keys(drive: Drive, request: Request, p: dict):
        return {"keys": [k.public() for k in auth.index.list_keys()]}

    def create_key(drive: Drive, request: Request, p: dict):
        workspace = p.get("workspace") or "default"
        engine.drive(workspace)  # validates the name
        key, token = auth.create_key(need(p, "name"), workspace, read_only=flag(p.get("read_only")))
        return {**key.public(), "token": token}

    def delete_key(drive: Drive, request: Request, p: dict):
        return {"deleted": auth.index.delete_key(request.path_params["key_id"])}

    async def index_page(request: Request) -> Response:
        html = resources.files("agentdocs").joinpath("web/index.html").read_text("utf-8")
        return HTMLResponse(html, headers={"Cache-Control": "no-cache"})

    async def healthz(request: Request) -> Response:
        return JSONResponse({"status": "ok", "version": __version__})

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):
        engine.resume()
        async with mcp.session_manager.run():
            yield
        if owns_engine:
            await run_in_threadpool(engine.close)

    routes = [
        Route("/", index_page),
        Route("/healthz", healthz),
        Route("/v1/info", endpoint(info)),
        Route("/v1/ls", endpoint(ls)),
        Route("/v1/glob", endpoint(glob)),
        Route("/v1/stat", endpoint(stat)),
        Route("/v1/read", endpoint(read)),
        Route("/v1/search", endpoint(search), methods=["GET", "POST"]),
        Route("/v1/grep", endpoint(grep), methods=["GET", "POST"]),
        Route("/v1/move", endpoint(move), methods=["POST"]),
        Route("/v1/edit", endpoint(edit), methods=["POST"]),
        Route("/v1/files/{path:path}", upload, methods=["PUT"]),
        Route("/v1/files/{path:path}", endpoint(download), methods=["GET"]),
        Route("/v1/files/{path:path}", endpoint(delete), methods=["DELETE"]),
        Route("/v1/keys", endpoint(list_keys, admin=True), methods=["GET"]),
        Route("/v1/keys", endpoint(create_key, admin=True), methods=["POST"]),
        Route("/v1/keys/{key_id}", endpoint(delete_key, admin=True), methods=["DELETE"]),
        Mount("/", app=mcp_app),
    ]
    middleware = [Middleware(AuthMiddleware, auth=auth, allowed_hosts=settings.allowed_hosts)]
    if settings.cors_origins:
        middleware.insert(0, Middleware(
            CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"],
            allow_headers=["*"],
        ))  # fmt: skip
    app = Starlette(routes=routes, middleware=middleware, lifespan=lifespan)
    app.state.engine = engine
    app.state.auth = auth
    return app
