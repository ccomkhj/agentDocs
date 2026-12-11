"""The BlobStore contract: opaque bytes by key. Originals live here, untouched."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator


class BlobStore(ABC):
    name: str = "blobs"

    @abstractmethod
    def put(self, key: str, data: bytes) -> None: ...

    @abstractmethod
    def get(self, key: str) -> bytes:
        """Return the blob; raise `KeyError` if it does not exist."""

    def stream(self, key: str, chunk_size: int = 1 << 20) -> Iterator[bytes]:
        """Yield the blob in pieces (backends override this to avoid buffering)."""
        data = self.get(key)
        for i in range(0, len(data), chunk_size):
            yield data[i : i + chunk_size]

    @abstractmethod
    def delete(self, key: str) -> None:
        """Remove the blob; a missing key is not an error."""

    def close(self) -> None:  # noqa: B027 - optional hook
        pass
