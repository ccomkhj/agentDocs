"""Mirror a bucket (or a prefix of one) from S3 or anything S3-compatible."""

from __future__ import annotations

import os
from collections.abc import Iterator

from ..errors import SourceError
from . import RemoteFile, Source


class S3Source(Source):
    """`s3://bucket/prefix`. Credentials and region come from the usual AWS settings;
    `AGENTDOCS_S3_ENDPOINT` (or `AWS_ENDPOINT_URL`) points at R2, MinIO or GCS."""

    def __init__(self, bucket: str, prefix: str = "", *, client=None):
        self.bucket = bucket
        self.prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
        self.id = f"s3://{bucket}/{self.prefix}".rstrip("/")
        if client is None:
            try:
                import boto3
            except ImportError as e:  # pragma: no cover
                raise RuntimeError("S3 sync needs boto3: pip install 'agentdocs-server[s3]'") from e
            endpoint = os.environ.get("AGENTDOCS_S3_ENDPOINT") or os.environ.get("AWS_ENDPOINT_URL")
            client = boto3.client("s3", endpoint_url=endpoint or None)
        self._s3 = client

    def _fetch(self, key: str) -> bytes:
        return self._s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def iter_files(self) -> Iterator[RemoteFile]:
        pages = self._s3.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=self.prefix
        )
        try:
            for page in pages:
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    if key.endswith("/"):  # a "folder" placeholder object
                        continue
                    yield RemoteFile(
                        path=key[len(self.prefix) :],
                        etag=obj["ETag"].strip('"'),
                        size=obj["Size"],
                        fetch=lambda key=key: self._fetch(key),
                    )
        except Exception as e:
            if isinstance(e, SourceError):
                raise
            raise SourceError(f"cannot list {self.id}: {e}") from e
