"""Blobs on S3 or anything that speaks its API (R2, MinIO, GCS interop, ...)."""

from __future__ import annotations

from collections.abc import Iterator

from .base import BlobStore


class S3BlobStore(BlobStore):
    name = "s3"

    def __init__(self, bucket: str, prefix: str = "", *, endpoint_url: str | None = None):
        try:
            import boto3
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("S3 storage needs boto3: pip install 'agentdocs-server[s3]'") from e
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self._s3 = boto3.client("s3", endpoint_url=endpoint_url or None)

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def put(self, key: str, data: bytes) -> None:
        self._s3.put_object(Bucket=self.bucket, Key=self._key(key), Body=data)

    def _body(self, key: str):
        try:
            return self._s3.get_object(Bucket=self.bucket, Key=self._key(key))["Body"]
        except self._s3.exceptions.NoSuchKey:
            raise KeyError(key) from None

    def get(self, key: str) -> bytes:
        return self._body(key).read()

    def stream(self, key: str, chunk_size: int = 1 << 20) -> Iterator[bytes]:
        return self._body(key).iter_chunks(chunk_size)  # the object is opened right here

    def delete(self, key: str) -> None:
        self._s3.delete_object(Bucket=self.bucket, Key=self._key(key))
