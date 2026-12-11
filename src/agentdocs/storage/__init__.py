"""Blob backends. `open_blob_store` picks one from a URL."""

from __future__ import annotations

import os
from urllib.parse import urlparse

from .base import BlobStore

__all__ = ["BlobStore", "open_blob_store"]


def open_blob_store(url: str) -> BlobStore:
    """Open a blob store from a URL.

    - `file:///var/lib/agentdocs/blobs` or a bare path -> local directory
    - `s3://bucket/optional/prefix` -> S3 compatible object storage; set
      `AGENTDOCS_S3_ENDPOINT` (or `AWS_ENDPOINT_URL`) for R2 / MinIO / GCS
    """
    if url.startswith("s3://"):
        from .s3 import S3BlobStore

        u = urlparse(url)
        endpoint = os.environ.get("AGENTDOCS_S3_ENDPOINT") or os.environ.get("AWS_ENDPOINT_URL")
        return S3BlobStore(u.netloc, u.path, endpoint_url=endpoint)
    from .local import LocalBlobStore

    return LocalBlobStore(url[len("file://") :] if url.startswith("file://") else url)
