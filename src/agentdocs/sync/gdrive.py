"""Mirror a Google Drive folder (My Drive or a shared drive), recursively.

Google Docs, Sheets and Slides have no bytes of their own, so they are exported:
Docs as Markdown, Sheets as .xlsx, Slides as .pptx. Other Google-native items
(Forms, Drawings, shortcuts...) are skipped.

Credentials, first match wins:

1. `AGENTDOCS_GDRIVE_TOKEN`: an OAuth access token with a Drive read scope.
   Handy for a quick try; it expires after about an hour.
2. Application Default Credentials via `google-auth`
   (`pip install 'agentdocs-server[gdrive]'`): a service-account key file named
   by `GOOGLE_APPLICATION_CREDENTIALS` (share the folder with the service
   account's e-mail address), or `gcloud auth application-default login
   --scopes=https://www.googleapis.com/auth/drive.readonly,...`.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator

from ..errors import InvalidRequest, SourceError
from . import RemoteFile, Source

API = "https://www.googleapis.com/drive/v3/files"
SCOPE = "https://www.googleapis.com/auth/drive.readonly"
FOLDER = "application/vnd.google-apps.folder"
_OOXML = "application/vnd.openxmlformats-officedocument."
# Google-native type -> export formats to try in order, as (MIME type, extension).
EXPORTS = {
    "application/vnd.google-apps.document": [
        ("text/markdown", ".md"),
        (_OOXML + "wordprocessingml.document", ".docx"),
    ],
    "application/vnd.google-apps.spreadsheet": [(_OOXML + "spreadsheetml.sheet", ".xlsx")],
    "application/vnd.google-apps.presentation": [(_OOXML + "presentationml.presentation", ".pptx")],
}
_FIELDS = "nextPageToken, files(id, name, mimeType, size, md5Checksum, modifiedTime, version)"
_ID = re.compile(r"[\w-]+")
# Path separators, control characters and bidi overrides cannot be part of a file name here.
_UNSAFE = re.compile(r"[/\\\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
MAX_DEPTH = 50

#: `get(url, params) -> response body`. Raises `SourceError`.
Transport = Callable[[str, dict], bytes]


class GoogleDriveSource(Source):
    """`gdrive://<folder-id>`; the id is the last part of the folder's URL, or `root`."""

    def __init__(self, folder_id: str, *, transport: Transport | None = None):
        if not _ID.fullmatch(folder_id or ""):
            raise InvalidRequest(f"invalid Google Drive folder id: {folder_id!r}")
        self.folder_id = folder_id
        self.id = f"gdrive://{folder_id}"
        self._get = transport or _http_transport(_token_provider())

    # -- listing -------------------------------------------------------------
    def _children(self, folder_id: str) -> list[dict]:
        items: list[dict] = []
        params = {
            "q": f"'{folder_id}' in parents and trashed = false",
            "fields": _FIELDS,
            "pageSize": "1000",
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        while True:
            page = json.loads(self._get(API, params))
            items += page.get("files", [])
            if not page.get("nextPageToken"):
                # A stable order makes the names given to duplicates stable too.
                return sorted(items, key=lambda f: (f.get("name", ""), f["id"]))
            params = {**params, "pageToken": page["nextPageToken"]}

    def iter_files(self) -> Iterator[RemoteFile]:
        queue = [(self.folder_id, "", 0)]
        visited = {self.folder_id}
        while queue:
            folder_id, prefix, depth = queue.pop(0)
            taken: set[str] = set()
            for item in self._children(folder_id):
                # Drive allows `/` in names and several items with the same name.
                name = _UNSAFE.sub("_", item.get("name") or "untitled").strip() or "untitled"
                kind = item.get("mimeType", "")
                exports = EXPORTS.get(kind)
                if exports and not name.lower().endswith(exports[0][1]):
                    name += exports[0][1]
                if name in taken:
                    stem, dot, ext = name.rpartition(".")
                    name = (
                        f"{stem} ({item['id'][:8]}).{ext}" if dot else f"{name} ({item['id'][:8]})"
                    )
                taken.add(name)
                path = prefix + name
                if kind == FOLDER:
                    if item["id"] not in visited and depth < MAX_DEPTH:
                        visited.add(item["id"])
                        queue.append((item["id"], path + "/", depth + 1))
                elif exports:
                    yield RemoteFile(
                        path=path,
                        # Native documents have no checksum; their version counter moves on
                        # every change.
                        etag=f"{item.get('version', '')}:{item.get('modifiedTime', '')}",
                        fetch=lambda item=item, exports=exports: self._export(item["id"], exports),
                    )
                elif kind.startswith("application/vnd.google-apps."):
                    what = kind.rsplit(".", 1)[-1]
                    yield RemoteFile(
                        path, "", lambda: b"", skip=f"Google {what} cannot be exported"
                    )
                else:
                    yield RemoteFile(
                        path=path,
                        etag=item.get("md5Checksum")
                        or f"{item.get('version', '')}:{item.get('modifiedTime', '')}",
                        size=int(item["size"]) if item.get("size") else None,
                        content_type=kind or None,
                        fetch=lambda item=item: self._download(item["id"]),
                    )

    # -- content -------------------------------------------------------------
    def _download(self, file_id: str) -> bytes:
        return self._get(f"{API}/{file_id}", {"alt": "media", "supportsAllDrives": "true"})

    def _export(self, file_id: str, formats: list[tuple[str, str]]) -> bytes:
        error: SourceError | None = None
        for mime, _ in formats:
            try:
                return self._get(f"{API}/{file_id}/export", {"mimeType": mime})
            except SourceError as e:
                error = e  # e.g. a format this document cannot be converted to
        raise error or SourceError("no export format")


# ---------------------------------------------------------------- transport
def _token_provider() -> Callable[[], str]:
    """A function returning a currently valid access token."""
    static = os.environ.get("AGENTDOCS_GDRIVE_TOKEN")
    if static:
        return lambda: static
    try:
        import google.auth
        from google.auth.transport.requests import Request
    except ImportError:
        raise SourceError(
            "Google Drive sync needs credentials: set AGENTDOCS_GDRIVE_TOKEN to an access "
            "token, or `pip install 'agentdocs-server[gdrive]'` and set "
            "GOOGLE_APPLICATION_CREDENTIALS to a service-account key file"
        ) from None
    try:
        credentials, _ = google.auth.default(scopes=[SCOPE])
    except Exception as e:
        raise SourceError(f"no Google credentials found: {e}") from None

    def token() -> str:
        if not credentials.valid:
            try:
                credentials.refresh(Request())
            except Exception as e:
                raise SourceError(f"could not get a Google access token: {e}") from None
        return credentials.token

    return token


def _http_transport(token: Callable[[], str], attempts: int = 5) -> Transport:
    def get(url: str, params: dict) -> bytes:
        full = url + "?" + urllib.parse.urlencode(params)
        for attempt in range(attempts):
            request = urllib.request.Request(full, headers={"Authorization": f"Bearer {token()}"})
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    return response.read()
            except urllib.error.HTTPError as e:
                detail = _error_message(e.read())
                # 403 doubles as "rate limit exceeded"; everything else there is final.
                retry = e.code in (429, 500, 502, 503, 504) or (
                    e.code == 403 and "ratelimit" in detail.lower().replace(" ", "")
                )
                if not retry or attempt == attempts - 1:
                    raise SourceError(f"Google Drive API error {e.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == attempts - 1:
                    raise SourceError(f"Google Drive is unreachable: {e}") from None
            time.sleep(min(2**attempt, 30))
        raise SourceError("unreachable")  # pragma: no cover

    return get


def _error_message(body: bytes) -> str:
    try:
        error = json.loads(body)["error"]
        reasons = " ".join(e.get("reason", "") for e in error.get("errors", []))
        return f"{error.get('message', '')} {reasons}".strip()[:300]
    except Exception:
        return body.decode("utf-8", "replace")[:300]
