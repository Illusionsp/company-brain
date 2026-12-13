"""Two-layer Redis cache for retrieval.

Layer 1 caches normalised query embeddings for 24 hours.
Layer 2 caches final grounded JSON responses for 1 hour.
Both keys are scoped by ``workspace_id`` and the current ``corpus_ver`` so any
document upload/delete instantly invalidates stale entries without scanning or
deleting individual keys.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Optional

from config import settings

logger = logging.getLogger(__name__)


def normalize_query(query: str) -> str:
    """Canonicalise whitespace and casing before hashing a query."""
    return " ".join(query.lower().split())


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class RAGCache:
    """Redis-backed cache with graceful degradation when Redis is unavailable."""

    def __init__(
        self,
        redis_url: Optional[str] = None,
        client: Optional[Any] = None,
        prefix: str = "rag",
    ) -> None:
        self.prefix = prefix
        self.enabled = True
        self.client = client

        if self.client is None:
            try:
                import redis

                self.client = redis.Redis.from_url(
                    redis_url or settings.REDIS_URL,
                    decode_responses=True,
                    socket_connect_timeout=1,
                    socket_timeout=1,
                    health_check_interval=30,
                )
            except ImportError:
                self.enabled = False
                logger.warning("redis package not installed — caching disabled")
            except Exception as exc:  # pragma: no cover - configuration error
                self.enabled = False
                logger.warning("Redis unavailable (%s) — caching disabled", exc)

    # ── Low-level safe operations ──────────────────────────────

    def _safe(self, operation, default=None):
        if not self.enabled or self.client is None:
            return default
        try:
            return operation()
        except Exception as exc:
            logger.debug("Redis operation failed: %s", exc)
            return default

    def ping(self) -> bool:
        """Return ``True`` when Redis responds to PING."""
        return bool(self._safe(lambda: self.client.ping(), False))

    # ── Corpus versioning ──────────────────────────────────────

    def _version_key(self, workspace_id: str) -> str:
        return f"corpus_ver:{workspace_id}"

    def corpus_version(self, workspace_id: str) -> int:
        """Return the current corpus version (``0`` if never written)."""
        value = self._safe(lambda: self.client.get(self._version_key(workspace_id)))
        try:
            return int(value or 0)
        except (TypeError, ValueError):
            return 0

    def bump_corpus_version(self, workspace_id: str) -> int:
        """Increment the corpus version, invalidating all scoped cache keys."""
        value = self._safe(lambda: self.client.incr(self._version_key(workspace_id)))
        return int(value or 0)

    # ── Embedding cache (24h) ──────────────────────────────────

    def _embedding_key(self, workspace_id: str, query: str, version: int) -> str:
        return (
            f"{self.prefix}:emb:{workspace_id}:{version}:"
            f"{_digest(normalize_query(query))}"
        )

    def get_query_embedding(
        self, workspace_id: str, query: str
    ) -> Optional[list[float]]:
        version = self.corpus_version(workspace_id)
        key = self._embedding_key(workspace_id, query, version)
        raw = self._safe(lambda: self.client.get(key))
        if not raw:
            return None
        try:
            embedding = json.loads(raw)
            return [float(value) for value in embedding]
        except (TypeError, ValueError, json.JSONDecodeError):
            return None

    def set_query_embedding(
        self,
        workspace_id: str,
        query: str,
        embedding: list[float],
        ttl_seconds: Optional[int] = None,
    ) -> None:
        version = self.corpus_version(workspace_id)
        key = self._embedding_key(workspace_id, query, version)
        ttl = ttl_seconds or settings.CACHE_EMBEDDING_TTL_SECONDS
        payload = json.dumps(embedding, separators=(",", ":"))
        self._safe(lambda: self.client.setex(key, ttl, payload))

    # ── Response cache (1h) ────────────────────────────────────

    def _response_key(
        self, workspace_id: str, query: str, version: int, scope: str = ""
    ) -> str:
        material = normalize_query(query)
        if scope:
            material = f"{material}|{scope}"
        return (
            f"{self.prefix}:resp:{workspace_id}:{version}:"
            f"{_digest(material)}"
        )

    def get_response(
        self,
        workspace_id: str,
        query: str,
        scope: str = "",
    ) -> Optional[dict]:
        version = self.corpus_version(workspace_id)
        key = self._response_key(workspace_id, query, version, scope)
        raw = self._safe(lambda: self.client.get(key))
        if not raw:
            return None
        try:
            value = json.loads(raw)
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None

    def set_response(
        self,
        workspace_id: str,
        query: str,
        response: dict,
        scope: str = "",
        ttl_seconds: Optional[int] = None,
    ) -> None:
        version = self.corpus_version(workspace_id)
        key = self._response_key(workspace_id, query, version, scope)
        ttl = ttl_seconds or settings.CACHE_RESPONSE_TTL_SECONDS
        payload = json.dumps(response, separators=(",", ":"), default=str)
        self._safe(lambda: self.client.setex(key, ttl, payload))

    # ── Metrics ────────────────────────────────────────────────

    def record_hit(self) -> None:
        self._safe(lambda: self.client.incr("metrics:cache_hits"))

    def record_miss(self) -> None:
        self._safe(lambda: self.client.incr("metrics:cache_misses"))

    def get_metrics(self) -> dict:
        """Return global cache hit/miss counters and hit rate."""
        values = self._safe(
            lambda: self.client.mget("metrics:cache_hits", "metrics:cache_misses"),
            [None, None],
        ) or [None, None]
        hits = int(values[0] or 0)
        misses = int(values[1] or 0)
        total = hits + misses
        return {
            "cache_hits": hits,
            "cache_misses": misses,
            "cache_hit_rate": round(hits / total, 4) if total else 0.0,
        }


_default_cache: Optional[RAGCache] = None


def get_cache() -> RAGCache:
    """Return the process-wide cache instance."""
    global _default_cache
    if _default_cache is None:
        _default_cache = RAGCache()
    return _default_cache


def set_cache(cache: Optional[RAGCache]) -> None:
    """Replace the process-wide cache (used by tests and workers)."""
    global _default_cache
    _default_cache = cache
