"""API keys and workspaces.

Three situations, from least to most setup:

1. No root key and no keys created: **open mode**. Anyone who can reach the
   server has full access, so it only answers requests addressed to localhost.
2. `AGENTDOCS_API_KEY` set: that root key has full access to every workspace.
3. Keys created with `agentdocs keys create`: each is bound to one workspace
   and optionally read-only. This is how you give each team or agent its own
   isolated drive.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import uuid
from dataclasses import dataclass

from .errors import PermissionDenied, Unauthorized
from .index import Index
from .models import ApiKey, now

TOKEN_PREFIX = "ad_"
DEFAULT_WORKSPACE = "default"


@dataclass(frozen=True)
class Principal:
    workspace: str
    read_only: bool = False
    admin: bool = False  # may manage keys and pick any workspace


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def bearer_token(authorization: str | None) -> str | None:
    """Extract the token from an `Authorization: Bearer <token>` header."""
    if not authorization:
        return None
    scheme, _, value = authorization.strip().partition(" ")
    return value.strip() or None if scheme.lower() == "bearer" else None


class Authenticator:
    def __init__(self, index: Index, root_key: str | None = None):
        self.index = index
        self.root_key = root_key or None

    @property
    def open(self) -> bool:
        """True when no credentials exist at all (local, single-user mode)."""
        return self.root_key is None and not self.index.list_keys()

    def authenticate(self, token: str | None, workspace: str | None = None) -> Principal:
        """Resolve a token (+ optionally requested workspace) to a principal."""
        if self.root_key is None and token is None and self.open:
            return Principal(workspace or DEFAULT_WORKSPACE, admin=True)
        if not token:
            raise Unauthorized("missing API key: send 'Authorization: Bearer <key>'")
        if self.root_key and hmac.compare_digest(token.encode(), self.root_key.encode()):
            return Principal(workspace or DEFAULT_WORKSPACE, admin=True)
        key = self.index.find_key(hash_token(token))
        if key is None:
            raise Unauthorized("invalid API key")
        if workspace and workspace != key.workspace:
            raise PermissionDenied(f"this key only has access to workspace {key.workspace!r}")
        return Principal(key.workspace, read_only=key.read_only)

    def create_key(
        self, name: str, workspace: str = DEFAULT_WORKSPACE, *, read_only: bool = False
    ) -> tuple[ApiKey, str]:
        """Create a key. The token is returned once and never stored in clear."""
        token = TOKEN_PREFIX + secrets.token_urlsafe(32)
        key = ApiKey(uuid.uuid4().hex[:12], name, workspace, read_only, now())
        self.index.create_key(key, hash_token(token))
        return key, token
