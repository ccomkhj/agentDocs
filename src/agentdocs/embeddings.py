"""Embedders turn text into unit vectors for semantic search.

Pick one with `AGENTDOCS_EMBEDDINGS=<provider>[:<model>]`:

- `model2vec` (default): static embeddings; small download, CPU only, no API key
- `fastembed`: ONNX transformer models (`pip install 'agentdocs-server[fastembed]'`)
- `openai`: any OpenAI-compatible `/embeddings` endpoint (OpenAI, Ollama, vLLM, ...)
- `hash`: dependency-free lexical hashing, for tests and air-gapped setups
- `none`: keyword search only
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
import zlib
from abc import ABC, abstractmethod

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_MODELS = {
    "model2vec": "minishlab/potion-retrieval-32M",
    "fastembed": "BAAI/bge-small-en-v1.5",
    "openai": "text-embedding-3-small",
}
MAX_EMBED_CHARS = 8000  # per input; chunks are far smaller


def _unit(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.maximum(norms, 1e-12)


class Embedder(ABC):
    """`id` names the vector space: vectors from different ids are never compared."""

    id: str

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return an `(n, dim)` float32 matrix of unit vectors."""

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class HashEmbedder(Embedder):
    """Feature hashing of words and character trigrams.

    Not semantic, but deterministic and instant; similar wording lands close.
    """

    _TOKEN = re.compile(r"\w+", re.UNICODE)

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.id = f"hash:{dim}"

    def _features(self, text: str):
        for word in self._TOKEN.findall(text.lower()):
            yield word, 1.0
            padded = f"^{word}$"
            for i in range(len(padded) - 2):
                yield padded[i : i + 3], 0.5

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat, weight in self._features(text[:MAX_EMBED_CHARS]):
                h = zlib.crc32(feat.encode("utf-8"))
                out[row, h % self.dim] += weight if (h >> 16) & 1 else -weight
        return _unit(out)


class _Lazy(Embedder):
    """Loads the model on first use, so startup stays instant."""

    def __init__(self, provider: str, model: str):
        self.model_name = model
        self.id = f"{provider}:{model}"
        self._model = None
        self._load_lock = threading.Lock()

    def _get(self):
        with self._load_lock:
            if self._model is None:
                log.info("loading embedding model %s", self.id)
                self._model = self._load()
            return self._model

    def _load(self):  # pragma: no cover - provider specific
        raise NotImplementedError


class Model2VecEmbedder(_Lazy):
    def __init__(self, model: str):
        super().__init__("model2vec", model)

    def _load(self):
        from model2vec import StaticModel

        return StaticModel.from_pretrained(self.model_name)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _unit(self._get().encode([t[:MAX_EMBED_CHARS] for t in texts]))


class FastEmbedEmbedder(_Lazy):
    def __init__(self, model: str):
        super().__init__("fastembed", model)

    def _load(self):
        try:
            from fastembed import TextEmbedding
        except ImportError as e:
            raise RuntimeError(
                "fastembed is not installed: pip install 'agentdocs-server[fastembed]'"
            ) from e
        return TextEmbedding(self.model_name)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _unit(np.stack(list(self._get().embed([t[:MAX_EMBED_CHARS] for t in texts]))))

    def embed_query(self, text: str) -> np.ndarray:
        return _unit(np.stack(list(self._get().query_embed([text]))))[0]


class OpenAIEmbedder(Embedder):
    """Works with every server implementing OpenAI's `POST /embeddings`."""

    def __init__(self, model: str, *, base_url: str | None = None, api_key: str | None = None):
        self.model_name = model
        self.id = f"openai:{model}"
        self.base_url = (
            base_url
            or os.environ.get("AGENTDOCS_OPENAI_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = (
            api_key
            or os.environ.get("AGENTDOCS_OPENAI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        self.batch_size = 64

    def _post(self, texts: list[str], attempts: int = 5) -> list[list[float]]:
        body = json.dumps({"model": self.model_name, "input": texts}).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.base_url}/embeddings", body, headers)
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.load(resp)["data"]
                return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]
            except urllib.error.HTTPError as e:
                if e.code not in (408, 429, 500, 502, 503, 504) or attempt == attempts - 1:
                    detail = e.read().decode("utf-8", "replace")[:300]
                    raise RuntimeError(f"embeddings API error {e.code}: {detail}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == attempts - 1:
                    raise RuntimeError(f"embeddings API unreachable: {e}") from e
            time.sleep(min(2**attempt, 20))
        raise RuntimeError("unreachable")  # pragma: no cover

    def embed_query(self, text: str) -> np.ndarray:
        # Someone is waiting for this one: a single quick retry, not a long back-off.
        vectors = self._post([text[:MAX_EMBED_CHARS] or " "], attempts=2)
        return _unit(np.asarray(vectors, dtype=np.float32))[0]

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t[:MAX_EMBED_CHARS] or " " for t in texts[i : i + self.batch_size]]
            out.extend(self._post(batch))
        return _unit(np.asarray(out, dtype=np.float32))


def make_embedder(spec: str | None) -> Embedder | None:
    """Build an embedder from `provider[:model]`; `none` disables semantic search."""
    spec = (spec or "").strip()
    if spec.lower() in ("", "none", "off", "false", "keyword"):
        return None
    provider, _, model = spec.partition(":")
    provider = provider.lower()
    if provider == "hash":
        return HashEmbedder(int(model) if model else 256)
    model = model or DEFAULT_MODELS.get(provider, "")
    if provider == "model2vec":
        return Model2VecEmbedder(model)
    if provider == "fastembed":
        return FastEmbedEmbedder(model)
    if provider == "openai":
        return OpenAIEmbedder(model)
    raise ValueError(
        f"unknown embeddings provider {provider!r} (use model2vec, fastembed, openai, hash or none)"
    )
