"""Shared test helpers (importable as `helpers`; see pytest `pythonpath`)."""

from __future__ import annotations

import os

import numpy as np

from agentdocs.config import Settings
from agentdocs.embeddings import Embedder


class ConceptEmbedder(Embedder):
    """A tiny deterministic 'semantic' model: synonyms share a dimension.

    Lets tests assert real semantic behaviour (a query matching a passage with
    no words in common) without downloading a model.
    """

    id = "concept:test"
    CONCEPTS = [
        {"car", "cars", "automobile", "vehicle", "vehicles", "driving"},
        {"refund", "refunds", "reimburse", "reimbursement", "money", "back", "chargeback"},
        {"retry", "retries", "backoff", "failure", "failures", "failed", "resilience"},
        {"login", "password", "authentication", "credentials", "signin", "sso"},
        {"cat", "cats", "kitten", "feline"},
        {"invoice", "invoices", "billing", "payment", "payments"},
    ]

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), len(self.CONCEPTS) + 1), dtype=np.float32)
        for i, text in enumerate(texts):
            words = set("".join(c if c.isalnum() else " " for c in text.lower()).split())
            for j, concept in enumerate(self.CONCEPTS):
                out[i, j] = len(words & concept)
            if not out[i].any():
                out[i, -1] = 1.0  # "none of the above"
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def make_settings(tmp_path, **overrides) -> Settings:
    values = {"data_dir": tmp_path / "data", "embeddings": "hash", "workers": 1}
    pg = os.environ.get("AGENTDOCS_TEST_POSTGRES_URL")
    if pg and overrides.pop("backend", "sqlite") == "postgres":
        values["database_url"] = pg
    overrides.pop("backend", None)
    values.update(overrides)
    return Settings(**values)
