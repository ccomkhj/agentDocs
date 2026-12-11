from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from agentdocs.embeddings import (
    HashEmbedder,
    Model2VecEmbedder,
    OpenAIEmbedder,
    make_embedder,
)


def test_factory():
    assert make_embedder("none") is None and make_embedder("") is None
    assert make_embedder("hash").id == "hash:256"
    assert make_embedder("hash:64").dim == 64
    m = make_embedder("model2vec")
    assert isinstance(m, Model2VecEmbedder) and m.id == "model2vec:minishlab/potion-retrieval-32M"
    assert make_embedder("model2vec:org/custom").model_name == "org/custom"
    assert make_embedder("openai").id == "openai:text-embedding-3-small"
    assert make_embedder("fastembed:BAAI/bge-base-en-v1.5").id == "fastembed:BAAI/bge-base-en-v1.5"
    with pytest.raises(ValueError, match="unknown embeddings provider"):
        make_embedder("word2vec")


def test_hash_embedder_is_deterministic_normalized_and_lexically_meaningful():
    e = HashEmbedder()
    vecs = e.embed_documents(["payment refund policy", "refund policies for payments", "cat"])
    assert vecs.shape == (3, 256) and vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(vecs, e.embed_documents(["payment refund policy",
                                                   "refund policies for payments", "cat"]))  # fmt: skip
    assert vecs[0] @ vecs[1] > 0.4 > abs(vecs[0] @ vecs[2])
    assert np.allclose(e.embed_query("cat"), vecs[2])
    assert np.isfinite(e.embed_documents([""])).all()


def test_model_loading_is_lazy():
    # Constructing must not download or import anything heavy.
    assert Model2VecEmbedder("definitely/not-a-real-model")._model is None


@pytest.fixture
def fake_openai():
    """A local server speaking the OpenAI embeddings protocol."""
    calls = []

    class Handler(BaseHTTPRequestHandler):
        fail_next = [0]

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append({"path": self.path, "auth": self.headers.get("Authorization"), **body})
            if Handler.fail_next[0]:
                Handler.fail_next[0] -= 1
                self.send_response(429)
                self.end_headers()
                return
            # Shuffled order on purpose: clients must sort by `index`.
            data = [{"index": i, "embedding": [float(len(t)), 1.0, 0.0]}
                    for i, t in enumerate(body["input"])][::-1]  # fmt: skip
            payload = json.dumps({"data": data}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", calls, Handler
    server.shutdown()


def test_openai_compatible_embedder(fake_openai):
    url, calls, _ = fake_openai
    e = OpenAIEmbedder("my-model", base_url=url, api_key="sk-test")
    e.batch_size = 2
    vecs = e.embed_documents(["a", "bbb", "ccccc"])
    assert vecs.shape == (3, 3)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert vecs[0, 0] < vecs[1, 0] < vecs[2, 0]  # order preserved across batches
    assert [c["input"] for c in calls] == [["a", "bbb"], ["ccccc"]]
    assert calls[0]["path"] == "/v1/embeddings" and calls[0]["model"] == "my-model"
    assert calls[0]["auth"] == "Bearer sk-test"
    assert e.embed_query("zz").shape == (3,)


def test_openai_embedder_retries_rate_limits(fake_openai, monkeypatch):
    url, calls, handler = fake_openai
    monkeypatch.setattr("agentdocs.embeddings.time.sleep", lambda s: None)
    handler.fail_next[0] = 2
    e = OpenAIEmbedder("m", base_url=url)
    assert e.embed_documents(["x"]).shape == (1, 3)
    assert len(calls) == 3 and calls[0]["auth"] is None


def test_openai_embedder_surfaces_hard_errors(monkeypatch):
    monkeypatch.setattr("agentdocs.embeddings.time.sleep", lambda s: None)
    e = OpenAIEmbedder("m", base_url="http://127.0.0.1:9/v1")
    with pytest.raises(RuntimeError, match="unreachable"):
        e.embed_documents(["x"])


def test_model2vec_embedder_with_a_local_model(tmp_path):
    """End to end through the real model2vec runtime, using a tiny model built on the spot."""
    pytest.importorskip("model2vec")
    from model2vec import StaticModel
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {"[UNK]": 0, "cat": 1, "kitten": 2, "invoice": 3, "payment": 4}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    vectors = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.1, 0.9, 0.0]],
        dtype=np.float32,
    )
    StaticModel(vectors, tokenizer).save_pretrained(tmp_path / "tiny-model")

    e = make_embedder(f"model2vec:{tmp_path / 'tiny-model'}")
    vecs = e.embed_documents(["cat", "kitten", "invoice payment"])
    assert vecs.shape == (3, 3) and vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert vecs[0] @ vecs[1] > 0.9 > 0.3 > vecs[0] @ vecs[2]
    assert np.allclose(e.embed_query("cat"), vecs[0], atol=1e-6)


def test_unavailable_model_degrades_to_keyword_search(tmp_path):
    """A model that cannot be loaded (offline, typo) must not break ingestion or search."""
    from agentdocs.service import Engine
    from helpers import make_settings

    settings = make_settings(tmp_path, embeddings=f"model2vec:{tmp_path / 'missing-model'}")
    with Engine(settings) as engine:
        d = engine.drive()
        rec = d.write("/a.md", "keyword search still works")
        assert rec.status == "ready" and rec.embedder is None
        res = d.search("keyword")
        assert res.mode == "keyword" and res.hits[0].path == "/a.md"
        assert "semantic search unavailable" in res.note
