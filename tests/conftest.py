"""Shared offline fixtures for the Company Brain test suite."""

from __future__ import annotations

import pytest

from tests.fakes import FakeQdrantClient, FakeRedis, install_qdrant_stub

# The suite runs against FakeQdrantClient, so no real Qdrant package is needed.
install_qdrant_stub()


@pytest.fixture
def qdrant_client() -> FakeQdrantClient:
    return FakeQdrantClient()


@pytest.fixture
def store(qdrant_client):
    from retrieval.vector_store import QdrantVectorStore

    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection="test_collection",
        embedding_dim=4,
    )
    vector_store.ensure_collection()
    return vector_store


@pytest.fixture
def active_store(monkeypatch, store):
    """Patch the module-level default store used by compatibility wrappers."""
    import retrieval.vector_store as vector_store

    monkeypatch.setattr(vector_store, "_store", store)
    return store


@pytest.fixture
def fake_redis() -> FakeRedis:
    return FakeRedis()


@pytest.fixture
def rag_cache(fake_redis):
    from retrieval.cache import RAGCache

    return RAGCache(client=fake_redis, prefix="rag")


@pytest.fixture
def active_cache(monkeypatch, rag_cache):
    import retrieval.cache as cache_module

    monkeypatch.setattr(cache_module, "_default_cache", rag_cache)
    return rag_cache
