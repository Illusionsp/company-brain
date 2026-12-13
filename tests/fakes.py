"""Lightweight in-memory fakes for Qdrant and Redis.

The fakes implement only the surface used by the application so the unit test
suite can run completely offline and in well under two seconds.
"""

from __future__ import annotations

import math
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any


def install_qdrant_stub() -> bool:
    """Install a tiny ``qdrant_client`` stub when the real package is absent.

    The unit tests only exercise the application's own logic against
    :class:`FakeQdrantClient`; they never open a network connection.  Building
    the handful of request objects locally keeps the test suite dependency-free
    and fast without changing production behaviour.
    """
    try:
        import qdrant_client  # noqa: F401
        return False
    except ImportError:
        pass

    @dataclass
    class VectorParams:
        size: int
        distance: Any

    @dataclass
    class FieldCondition:
        key: str
        match: Any

    @dataclass
    class MatchValue:
        value: Any

    @dataclass
    class Filter:
        must: Any = None
        must_not: Any = None

    @dataclass
    class PointStruct:
        id: Any
        vector: Any
        payload: Any

    class Distance:
        COSINE = "Cosine"

    class PayloadSchemaType:
        KEYWORD = "keyword"
        TEXT = "text"

    class QdrantClient:  # pragma: no cover - replaced by FakeQdrantClient
        def __init__(self, *args, **kwargs):
            raise RuntimeError("Stub QdrantClient cannot connect; pass a fake client")

    models = types.ModuleType("qdrant_client.http.models")
    for cls in (
        VectorParams,
        FieldCondition,
        MatchValue,
        Filter,
        PointStruct,
        Distance,
        PayloadSchemaType,
    ):
        setattr(models, cls.__name__, cls)

    http_module = types.ModuleType("qdrant_client.http")
    http_module.models = models

    client_module = types.ModuleType("qdrant_client")
    client_module.QdrantClient = QdrantClient
    client_module.http = http_module

    sys.modules.setdefault("qdrant_client", client_module)
    sys.modules.setdefault("qdrant_client.http", http_module)
    sys.modules.setdefault("qdrant_client.http.models", models)
    return True



def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    magnitude_a = math.sqrt(sum(x * x for x in a))
    magnitude_b = math.sqrt(sum(x * x for x in b))
    return dot / (magnitude_a * magnitude_b) if magnitude_a and magnitude_b else 0.0


def _condition_matches(payload: dict, condition: Any) -> bool:
    key = getattr(condition, "key", None)
    if key is None:
        return False
    match = getattr(condition, "match", None)
    value = getattr(match, "value", None)
    if value is not None:
        actual = payload.get(key)
        if isinstance(actual, list):
            return value in actual
        return actual == value
    text = getattr(match, "text", None)
    if text is not None:
        return str(text).lower() in str(payload.get(key, "")).lower()
    return False


def _filter_matches(payload: dict, flt: Any) -> bool:
    if flt is None:
        return True
    must = getattr(flt, "must", None) or []
    must_not = getattr(flt, "must_not", None) or []
    should = getattr(flt, "should", None) or []
    if must and not all(_condition_matches(payload, condition) for condition in must):
        return False
    if must_not and any(
        _condition_matches(payload, condition) for condition in must_not
    ):
        return False
    if should and not any(_condition_matches(payload, condition) for condition in should):
        return False
    return True


class FakeQdrantClient:
    """Minimal in-memory Qdrant client used by tests."""

    def __init__(self) -> None:
        self.collections: set[str] = set()
        self.points: dict[str, dict] = {}
        self.payload_indexes: list[tuple[str, str]] = []

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_collection(self, collection_name: str, vectors_config=None) -> None:
        self.collections.add(collection_name)

    def create_payload_index(
        self,
        collection_name: str,
        field_name: str,
        field_schema=None,
        wait: bool = True,
    ) -> None:
        self.payload_indexes.append((field_name, str(field_schema)))

    def get_collections(self):
        return SimpleNamespace(
            collections=[SimpleNamespace(name=name) for name in self.collections]
        )

    def upsert(self, collection_name: str, points, wait: bool = True) -> None:
        for point in points:
            self.points[str(point.id)] = {
                "id": str(point.id),
                "vector": list(point.vector),
                "payload": dict(point.payload or {}),
            }

    def query_points(
        self,
        collection_name: str,
        query,
        query_filter=None,
        limit: int = 10,
        with_payload: bool = True,
    ):
        scored = []
        for point in self.points.values():
            if not _filter_matches(point["payload"], query_filter):
                continue
            score = _cosine(query, point["vector"])
            scored.append(
                SimpleNamespace(
                    id=point["id"],
                    payload=dict(point["payload"]),
                    score=score,
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return SimpleNamespace(points=scored[:limit])

    def scroll(
        self,
        collection_name: str,
        scroll_filter=None,
        limit: int = 100,
        offset: Optional[int] = None,
        with_payload: bool = True,
        with_vectors: bool = False,
    ):
        matching = sorted(
            (
                point
                for point in self.points.values()
                if _filter_matches(point["payload"], scroll_filter)
            ),
            key=lambda item: item["id"],
        )
        start = int(offset or 0)
        batch = matching[start : start + limit]
        next_offset = start + limit if start + limit < len(matching) else None
        return (
            [
                SimpleNamespace(id=point["id"], payload=dict(point["payload"]))
                for point in batch
            ],
            next_offset,
        )

    def delete(self, collection_name: str, points_selector=None, wait: bool = True) -> None:
        if points_selector is None:
            self.points.clear()
            return
        if isinstance(points_selector, (list, tuple, set)):
            for point_id in points_selector:
                self.points.pop(str(point_id), None)
            return
        doomed = [
            point_id
            for point_id, point in self.points.items()
            if _filter_matches(point["payload"], points_selector)
        ]
        for point_id in doomed:
            self.points.pop(point_id, None)

    def count(self, collection_name: str, count_filter=None, exact: bool = True):
        total = sum(
            1
            for point in self.points.values()
            if _filter_matches(point["payload"], count_filter)
        )
        return SimpleNamespace(count=total)


class FakeRedis:
    """Minimal in-memory Redis used by cache tests."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.ttls: dict[str, int] = {}

    def ping(self) -> bool:
        return True

    def get(self, key: str):
        return self.values.get(key)

    def set(self, key: str, value) -> bool:
        self.values[key] = str(value)
        return True

    def setex(self, key: str, ttl: int, value) -> bool:
        self.values[key] = str(value)
        self.ttls[key] = int(ttl)
        return True

    def incr(self, key: str) -> int:
        current = int(self.values.get(key, 0))
        current += 1
        self.values[key] = str(current)
        return current

    def mget(self, *keys):
        return [self.values.get(key) for key in keys]

    def delete(self, *keys) -> int:
        removed = 0
        for key in keys:
            if key in self.values:
                removed += 1
                self.values.pop(key, None)
                self.ttls.pop(key, None)
        return removed
