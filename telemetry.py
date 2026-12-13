"""Stage-by-stage RAG telemetry.

Each query is appended to ``logs/rag_traces.jsonl`` with per-stage latency,
cache status, token counts and estimated cost.  The API's ``/metrics`` endpoint
aggregates the most recent traces into a small operational summary.
"""

from __future__ import annotations

import json
import logging
import math
import threading
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Optional

from config import settings

logger = logging.getLogger(__name__)


@dataclass
class RAGTrace:
    """One query's complete pipeline trace."""

    question: str
    workspace_id: str
    session_id: str = "default"
    cache_hit: bool = False
    embed_ms: float = 0.0
    qdrant_ms: float = 0.0
    rerank_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0
    top_rerank_score: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    status: str = "ok"
    provider: str = ""
    model: str = ""
    candidates: int = 0
    used_chunks: int = 0
    error: Optional[str] = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )


class RAGTracer:
    """Append-only JSONL tracer with a thread-safe writer."""

    def __init__(self, path: Optional[str] = None) -> None:
        self.path = Path(path or settings.TRACE_LOG_PATH)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, trace: RAGTrace | dict) -> None:
        record = asdict(trace) if isinstance(trace, RAGTrace) else dict(trace)
        record.setdefault(
            "timestamp", datetime.now(timezone.utc).isoformat(timespec="seconds")
        )
        line = json.dumps(record, default=str, ensure_ascii=False)
        try:
            with self._lock:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        except OSError as exc:  # pragma: no cover - disk failures
            logger.warning("Could not write trace: %s", exc)

    def read_traces(self, limit: int = 5000) -> list[dict]:
        """Read the most recent traces from disk."""
        if not self.path.exists():
            return []
        records: Deque[dict] = deque(maxlen=limit)
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        value = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(value, dict):
                        records.append(value)
        except OSError as exc:  # pragma: no cover - disk failures
            logger.warning("Could not read traces: %s", exc)
        return list(records)


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return round(ordered[index], 3)


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 3)


def aggregate_metrics(
    records: list[dict],
    cache_metrics: Optional[dict] = None,
    target_ms: Optional[int] = None,
) -> dict:
    """Aggregate traces into cache, latency, token and cost metrics."""
    target = target_ms or settings.RETRIEVAL_LATENCY_TARGET_MS
    retrieval_rerank = [
        float(record.get("embed_ms", 0) or 0)
        + float(record.get("qdrant_ms", 0) or 0)
        + float(record.get("rerank_ms", 0) or 0)
        for record in records
    ]
    retrieval_only = [
        float(record.get("embed_ms", 0) or 0)
        + float(record.get("qdrant_ms", 0) or 0)
        for record in records
    ]
    rerank_only = [float(record.get("rerank_ms", 0) or 0) for record in records]
    totals = [float(record.get("total_ms", 0) or 0) for record in records]

    trace_hits = sum(1 for record in records if record.get("cache_hit"))
    cache_hits = int((cache_metrics or {}).get("cache_hits", trace_hits) or 0)
    cache_misses = int((cache_metrics or {}).get("cache_misses", 0) or 0)
    cache_total = cache_hits + cache_misses
    hit_rate = (
        round(cache_hits / cache_total, 4)
        if cache_total
        else round(trace_hits / len(records), 4)
        if records
        else 0.0
    )

    average_retrieval_rerank = _mean(retrieval_rerank)
    p95_retrieval_rerank = _percentile(retrieval_rerank, 0.95)
    status_counts = dict(Counter(record.get("status", "unknown") for record in records))

    return {
        "total_queries": len(records),
        "cache_hit_rate": hit_rate,
        "cache": {
            "hits": cache_hits,
            "misses": cache_misses,
            "hit_rate": hit_rate,
        },
        "latency_ms": {
            "avg_embed": _mean([float(record.get("embed_ms", 0) or 0) for record in records]),
            "avg_qdrant": _mean([float(record.get("qdrant_ms", 0) or 0) for record in records]),
            "avg_retrieval": _mean(retrieval_only),
            "avg_rerank": _mean(rerank_only),
            "avg_retrieval_rerank": average_retrieval_rerank,
            "p95_retrieval_rerank": p95_retrieval_rerank,
            "avg_llm": _mean([float(record.get("llm_ms", 0) or 0) for record in records]),
            "avg_total": _mean(totals),
            "p95_total": _percentile(totals, 0.95),
            "target_retrieval_rerank": target,
            "within_target": p95_retrieval_rerank < target,
            "avg_within_target": average_retrieval_rerank < target,
        },
        "avg_retrieval_rerank_ms": average_retrieval_rerank,
        "p95_retrieval_rerank_ms": p95_retrieval_rerank,
        "tokens": {
            "prompt": sum(int(record.get("prompt_tokens", 0) or 0) for record in records),
            "completion": sum(
                int(record.get("completion_tokens", 0) or 0) for record in records
            ),
            "total": sum(int(record.get("total_tokens", 0) or 0) for record in records),
        },
        "cumulative_cost_usd": round(
            sum(float(record.get("cost_usd", 0) or 0) for record in records), 6
        ),
        "status_counts": status_counts,
    }
