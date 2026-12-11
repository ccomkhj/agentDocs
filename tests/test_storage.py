from __future__ import annotations

import pytest

from agentdocs.storage import open_blob_store
from agentdocs.storage.local import LocalBlobStore


@pytest.fixture(params=["local", "s3"])
def store(request, tmp_path, monkeypatch):
    if request.param == "local":
        yield open_blob_store(f"file://{tmp_path}/blobs")
        return
    boto3 = pytest.importorskip("boto3")
    moto = pytest.importorskip("moto")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("AGENTDOCS_S3_ENDPOINT", raising=False)
    with moto.mock_aws():
        boto3.client("s3").create_bucket(Bucket="agentdocs-test")
        yield open_blob_store("s3://agentdocs-test/some/prefix")


def test_roundtrip(store):
    store.put("ws/ab/key1", b"hello")
    assert store.get("ws/ab/key1") == b"hello"
    store.put("ws/ab/key1", b"replaced")
    assert store.get("ws/ab/key1") == b"replaced"
    assert b"".join(store.stream("ws/ab/key1")) == b"replaced"


def test_streaming_large_blob(store):
    data = bytes(range(256)) * 20_000  # ~5 MB
    store.put("big", data)
    chunks = list(store.stream("big", chunk_size=1 << 20))
    assert len(chunks) >= 5 and b"".join(chunks) == data


def test_missing_and_delete(store):
    with pytest.raises(KeyError):
        store.get("nope")
    with pytest.raises(KeyError):
        list(store.stream("nope"))
    store.put("k", b"x")
    store.delete("k")
    store.delete("k")  # idempotent
    with pytest.raises(KeyError):
        store.get("k")


def test_local_store_rejects_escaping_keys(tmp_path):
    store = LocalBlobStore(tmp_path / "blobs")
    for key in ["../outside", "a/../../outside", "/etc/passwd"]:
        with pytest.raises(ValueError):
            store.put(key, b"x")
    assert not (tmp_path / "outside").exists()


def test_engine_on_s3(tmp_path, monkeypatch):
    """The whole pipeline works with blobs in object storage."""
    boto3 = pytest.importorskip("boto3")
    moto = pytest.importorskip("moto")
    from agentdocs.service import Engine
    from helpers import make_settings

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    with moto.mock_aws():
        s3 = boto3.client("s3")
        s3.create_bucket(Bucket="drive")
        settings = make_settings(tmp_path, storage_url="s3://drive/blobs", embeddings="none")
        with Engine(settings) as engine:
            d = engine.drive()
            d.write("/a.md", "stored in object storage")
            assert d.read_bytes("/a.md") == b"stored in object storage"
            assert d.stats()["storage"] == "s3"
            keys = [o["Key"] for o in s3.list_objects_v2(Bucket="drive")["Contents"]]
            assert len(keys) == 1 and keys[0].startswith("blobs/default/")
            d.write("/a.md", "v2")
            d.delete("/a.md")
            assert "Contents" not in s3.list_objects_v2(Bucket="drive")


def test_stream_fails_at_once_for_a_missing_blob_and_outlives_a_delete(store):
    with pytest.raises(KeyError):
        store.stream("ws/ab/never-stored")
    store.put("ws/ab/k", b"abc" * 1000)
    stream = store.stream("ws/ab/k", chunk_size=1000)
    if isinstance(store, LocalBlobStore):
        store.delete("ws/ab/k")
    assert b"".join(stream) == b"abc" * 1000
