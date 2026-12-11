"""Exception hierarchy. Every user-facing failure maps to one of these."""

from __future__ import annotations


class AgentDocsError(Exception):
    """Base class; `status` is the HTTP status the API layer responds with."""

    status = 400


class NotFound(AgentDocsError):
    status = 404


class InvalidPath(AgentDocsError):
    status = 400


class InvalidRequest(AgentDocsError):
    status = 400


class Conflict(AgentDocsError):
    status = 409


class TooLarge(AgentDocsError):
    status = 413


class PermissionDenied(AgentDocsError):
    status = 403


class Unauthorized(AgentDocsError):
    status = 401


class SourceError(AgentDocsError):
    """An external source (S3, Google Drive...) could not be read."""

    status = 502
