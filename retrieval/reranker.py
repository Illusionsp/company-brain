"""Cross-encoder reranking with a confidence guardrail.

Retrieved candidates are scored by ``cross-encoder/ms-marco-MiniLM-L-6-v2``.
The top score is exposed so the API can short-circuit before spending LLM
tokens when the evidence is too weak.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

from config import settings
from retrieval.vector_store import SearchResult

logger = logging.getLogger(__name__)
_model = None


@dataclass
class RerankOutcome:
    """Reranked results plus metadata used by the guardrail and telemetry."""

    results: List[SearchResult]
    top_score: float
    used_cross_encoder: bool


def rerank(
    query: str,
    candidates: List[SearchResult],
    top_k: int = 4,
) -> List[SearchResult]:
    """Rerank candidates and return the top ``top_k``.

    Kept as a list-returning API for backwards compatibility.
    """
    return rerank_with_metadata(query, candidates, top_k).results


def rerank_with_metadata(
    query: str,
    candidates: List[SearchResult],
    top_k: int = 4,
) -> RerankOutcome:
    """Rerank candidates and return scores plus fallback information."""
    if not candidates:
        return RerankOutcome(results=[], top_score=0.0, used_cross_encoder=False)
    top_k = max(1, int(top_k))
    return _rerank_local(query, candidates, top_k)


def is_confident(
    top_score: float,
    threshold: Optional[float] = None,
) -> bool:
    """Return whether the top rerank score clears the configured threshold."""
    value = settings.RERANK_SCORE_THRESHOLD if threshold is None else threshold
    return top_score >= value


def _rerank_local(
    query: str,
    candidates: List[SearchResult],
    top_k: int,
) -> RerankOutcome:
    global _model
    try:
        from sentence_transformers import CrossEncoder

        if _model is None:
            logger.info("Loading cross-encoder %s (first call only)...", settings.RERANKER_MODEL)
            _model = CrossEncoder(settings.RERANKER_MODEL)
            logger.info("Cross-encoder loaded ✅")

        pairs = [(query, candidate.content) for candidate in candidates]
        raw_scores = _model.predict(pairs)
        scores = [float(score) for score in raw_scores]

        for candidate, score in zip(candidates, scores):
            candidate.rerank_score = round(score, 4)

        candidates.sort(key=lambda item: item.rerank_score, reverse=True)
        top_score = candidates[0].rerank_score if candidates else 0.0
        logger.info(
            "Reranked %d → %d | top score: %.4f",
            len(candidates),
            min(top_k, len(candidates)),
            top_score,
        )
        return RerankOutcome(
            results=candidates[:top_k],
            top_score=top_score,
            used_cross_encoder=True,
        )

    except ImportError:
        logger.warning("sentence-transformers not installed — using hybrid scores")
        return _fallback(candidates, top_k)
    except Exception as exc:
        logger.warning("Rerank failed (%s) — using hybrid scores", exc)
        return _fallback(candidates, top_k)


def _fallback(candidates: List[SearchResult], top_k: int) -> RerankOutcome:
    candidates.sort(key=lambda item: item.hybrid_score, reverse=True)
    top_score = candidates[0].hybrid_score if candidates else 0.0
    return RerankOutcome(
        results=candidates[:top_k],
        top_score=top_score,
        used_cross_encoder=False,
    )
