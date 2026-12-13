"""Local sentence-transformers embedding model.

Documents and queries are embedded with a normalised, batched
``BAAI/bge-small-en-v1.5`` model.  Loading is lazy so unit tests can run
without downloading model weights.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import List, Optional

from config import settings

logger = logging.getLogger(__name__)

_model = None
_model_lock = threading.Lock()


def get_embedding_model():
    """Return the lazily-loaded SentenceTransformer instance."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                logger.info(
                    "Loading embedding model %s (first call only)...",
                    settings.EMBEDDING_MODEL,
                )
                _model = SentenceTransformer(settings.EMBEDDING_MODEL)
                logger.info("Embedding model loaded ✅")
    return _model


def embedding_dimension() -> int:
    """Return the configured vector dimension."""
    return settings.EMBEDDING_DIM


def embed_texts_sync(
    texts: List[str],
    batch_size: Optional[int] = None,
) -> List[List[float]]:
    """Embed texts synchronously in batches with L2-normalised vectors."""
    if not texts:
        return []

    model = get_embedding_model()
    vectors = model.encode(
        texts,
        batch_size=batch_size or settings.EMBED_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return vectors.tolist()


async def embed_texts(
    texts: List[str],
    batch_size: Optional[int] = None,
) -> List[List[float]]:
    """Async wrapper around :func:`embed_texts_sync` using a worker thread."""
    if not texts:
        return []
    return await asyncio.to_thread(embed_texts_sync, texts, batch_size)


async def embed_query(text: str) -> List[float]:
    """Embed a single query string."""
    vectors = await embed_texts([text])
    return vectors[0] if vectors else [0.0] * embedding_dimension()
