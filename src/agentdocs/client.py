"""Python clients. Both return the same JSON-shaped dicts as the REST API.

- `Client("https://docs.example.com", api_key=...)` talks to a server.
- `LocalClient(drive)` runs in-process against a `Drive` (no server needed).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from urllib.parse import quote, urlencode

from . import errors
from .service import Drive

_BY_STATUS = {
    401: errors.Unauthorized,
    403: errors.PermissionDenied,
    404: errors.NotFound,
    409: errors.Conflict,
    413: errors.TooLarge,
}


class LocalClient:
    """The canonical JSON view of a `Drive`; the REST API serves exactly this."""

    def __init__(self, drive: Drive):
        self.drive = drive

    def info(self) -> dict:
        from . import __version__

        return {"name": "agentdocs", "version": __version__, "read_only": self.drive.read_only,
                **self.drive.stats()}  # fmt: skip

    def ls(self, path: str = "/") -> dict:
        return {"path": path or "/", "entries": [e.public() for e in self.drive.ls(path or "/")]}

    def glob(self, pattern: str, path: str = "/", limit: int = 1000) -> dict:
        return {"files": [f.public() for f in self.drive.glob(pattern, path or "/", limit=limit)]}

    def stat(self, path: str) -> dict:
        return self.drive.stat(path).public()

    def read(self, path: str, offset: int = 1, limit: int | None = None) -> dict:
        r = self.drive.read(path, offset, limit)
        return {"file": r.file.public(), "start": r.start, "total_lines": r.total_lines,
                "truncated": r.truncated, "lines": r.lines}  # fmt: skip

    def search(
        self, query: str, *, path: str | None = None, glob: str | None = None,
        mode: str = "hybrid", limit: int = 10,
    ) -> dict:  # fmt: skip
        res = self.drive.search(query, path=path, glob=glob, mode=mode, limit=limit)
        out = {"mode": res.mode, "results": [h.public() for h in res.hits]}
        if res.note:
            out["note"] = res.note
        return out

    def grep(
        self, pattern: str, *, path: str | None = None, glob: str | None = None,
        ignore_case: bool = False, context: int = 0, limit: int = 100, files_only: bool = False,
    ) -> dict:  # fmt: skip
        res = self.drive.grep(pattern, path=path, glob=glob, ignore_case=ignore_case,
                              context=context, limit=limit, files_only=files_only)  # fmt: skip
        return {
            "matches": [
                {"path": m.path, "line": m.line, "text": m.text,
                 **({"before": m.before, "after": m.after} if m.before or m.after else {})}
                for m in res.matches
            ],
            "counts": res.counts,
            "truncated": res.truncated,
            "files_scanned": res.files_scanned,
            "used_index": res.indexed,
        }  # fmt: skip

    def put(
        self, path: str, data: bytes, *, content_type: str | None = None, wait: bool = True
    ) -> dict:
        return self.drive.put(path, data, content_type=content_type, wait=wait).public()

    def write(self, path: str, text: str) -> dict:
        return self.put(path, text.encode("utf-8"), content_type="text/plain; charset=utf-8")

    def edit(
        self, path: str, old_string: str, new_string: str, *, replace_all: bool = False
    ) -> dict:
        return self.drive.edit(path, old_string, new_string, replace_all=replace_all).public()

    def move(self, source: str, destination: str) -> dict:
        return {"moved": self.drive.move(source, destination)}

    def delete(self, path: str, *, recursive: bool = False) -> dict:
        return {"deleted": self.drive.delete(path, recursive=recursive)}

    def download(self, path: str) -> bytes:
        return self.drive.read_bytes(path)


class Client(LocalClient):
    """REST client for a remote agentDocs server (standard library only)."""

    def __init__(
        self, url: str, api_key: str | None = None, *, workspace: str | None = None,
        timeout: float = 120,
    ):  # fmt: skip
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.headers = {"User-Agent": "agentdocs-client"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        if workspace:
            self.headers["X-AgentDocs-Workspace"] = workspace

    def _request(
        self, method: str, path: str, *, params: dict | None = None, body=None,
        data: bytes | None = None, headers: dict | None = None, raw: bool = False,
    ):  # fmt: skip
        url = self.url + path
        params = {k: v for k, v in (params or {}).items() if v is not None}
        if params:
            url += "?" + urlencode({k: str(v).lower() if isinstance(v, bool) else v
                                    for k, v in params.items()})  # fmt: skip
        hdrs = {**self.headers, **(headers or {})}
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = resp.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            try:
                message = json.loads(detail)["error"]["message"]
            except Exception:
                message = detail[:300] or e.reason
            exc = _BY_STATUS.get(e.code, errors.AgentDocsError)(message)
            exc.status = e.code
            raise exc from None
        except urllib.error.URLError as e:
            raise errors.AgentDocsError(f"cannot reach {self.url}: {e.reason}") from None
        return payload if raw else json.loads(payload)

    @staticmethod
    def _file(path: str) -> str:
        return "/v1/files/" + quote(path.lstrip("/"))

    def info(self) -> dict:
        return self._request("GET", "/v1/info")

    def ls(self, path: str = "/") -> dict:
        return self._request("GET", "/v1/ls", params={"path": path})

    def glob(self, pattern: str, path: str = "/", limit: int = 1000) -> dict:
        return self._request("GET", "/v1/glob",
                             params={"pattern": pattern, "path": path, "limit": limit})  # fmt: skip

    def stat(self, path: str) -> dict:
        return self._request("GET", "/v1/stat", params={"path": path})

    def read(self, path: str, offset: int = 1, limit: int | None = None) -> dict:
        return self._request("GET", "/v1/read",
                             params={"path": path, "offset": offset, "limit": limit})  # fmt: skip

    def search(self, query, *, path=None, glob=None, mode="hybrid", limit=10) -> dict:
        return self._request("POST", "/v1/search", body={
            "query": query, "path": path, "glob": glob, "mode": mode, "limit": limit})  # fmt: skip

    def grep(self, pattern, *, path=None, glob=None, ignore_case=False, context=0, limit=100,
             files_only=False) -> dict:  # fmt: skip
        return self._request("POST", "/v1/grep", body={
            "pattern": pattern, "path": path, "glob": glob, "ignore_case": ignore_case,
            "context": context, "limit": limit, "files_only": files_only})  # fmt: skip

    def put(self, path, data, *, content_type=None, wait=True) -> dict:
        return self._request(
            "PUT", self._file(path), params={"wait": wait}, data=data,
            headers={"Content-Type": content_type or "application/octet-stream"},
        )  # fmt: skip

    def edit(self, path, old_string, new_string, *, replace_all=False) -> dict:
        return self._request("POST", "/v1/edit", body={
            "path": path, "old_string": old_string, "new_string": new_string,
            "replace_all": replace_all})  # fmt: skip

    def move(self, source: str, destination: str) -> dict:
        return self._request("POST", "/v1/move",
                             body={"source": source, "destination": destination})  # fmt: skip

    def delete(self, path: str, *, recursive: bool = False) -> dict:
        return self._request("DELETE", self._file(path), params={"recursive": recursive})

    def download(self, path: str) -> bytes:
        return self._request("GET", self._file(path), raw=True)
