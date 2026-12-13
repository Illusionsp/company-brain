"""Persistent Qdrant hybrid vector store.

Dense vectors are stored in Qdrant with deterministic UUID point ids
(``uuid5(doc_id:chunk_index)``) so re-indexing overwrites chunks instead of
duplicating them.  Retrieval combines Qdrant cosine similarity with an
in-process BM25 score over the dense candidate pool.  Feedback and light
administrative metadata remain in SQLite because they are unrelated to the
vector index.
"""

from __future__ import annotations

import logging
import math
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional, Sequence

from config import settings
from ingestion.chunker import Chunk
from ingestion.parser import sha256_text

logger = logging.getLogger(__name__)

try:  # pragma: no cover - import guard for optional local tooling
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qmodels

    QDRANT_AVAILABLE = True
except ImportError:  # pragma: no cover
    QdrantClient = None  # type: ignore[assignment]
    qmodels = None  # type: ignore[assignment]
    QDRANT_AVAILABLE = False

DB_PATH = "data/company_brain.db"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class SearchResult:
    """A retrieved chunk with retrieval and reranking scores."""

    chunk_id: str
    doc_name: str
    content: str
    semantic_score: float
    bm25_score: float
    hybrid_score: float
    rerank_score: float = 0.0
    section_path: str = ""
    filename: str = ""
    doc_id: str = ""
    workspace_id: str = ""
    chunk_index: int = 0
    metadata: dict = field(default_factory=dict)


# ── Scoring helpers ────────────────────────────────────────────


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    magnitude_a = math.sqrt(sum(x * x for x in a))
    magnitude_b = math.sqrt(sum(x * x for x in b))
    return dot / (magnitude_a * magnitude_b) if magnitude_a and magnitude_b else 0.0


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _bm25(
    query_terms: Sequence[str],
    document: str,
    avg_doc_len: float,
    n_docs: int,
    document_frequency: dict[str, int],
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """Compute a BM25 score for one document."""
    words = _tokenize(document)
    doc_len = len(words) or 1
    term_frequencies: dict[str, int] = {}
    for word in words:
        term_frequencies[word] = term_frequencies.get(word, 0) + 1

    score = 0.0
    for term in query_terms:
        frequency = term_frequencies.get(term, 0)
        if frequency == 0:
            continue
        df = document_frequency.get(term, 0)
        idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        denominator = frequency + k1 * (1 - b + b * doc_len / (avg_doc_len or 1))
        score += idf * (frequency * (k1 + 1)) / denominator
    return score


def _minmax(scores: Sequence[float]) -> List[float]:
    if not scores:
        return []
    lowest = min(scores)
    highest = max(scores)
    if math.isclose(lowest, highest):
        return [1.0 if highest > 0 else 0.0 for _ in scores]
    span = highest - lowest
    return [(score - lowest) / span for score in scores]


def make_point_id(doc_id: str, chunk_index: int) -> str:
    """Return a deterministic UUID for ``doc_id:chunk_index``."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{chunk_index}"))


# ── Qdrant store ───────────────────────────────────────────────


class QdrantVectorStore:
    """Thin, testable wrapper around a Qdrant collection."""

    def __init__(
        self,
        url: Optional[str] = None,
        collection: Optional[str] = None,
        api_key: Optional[str] = None,
        embedding_dim: Optional[int] = None,
        client: Optional[Any] = None,
    ) -> None:
        if client is None and not QDRANT_AVAILABLE:
            raise RuntimeError(
                "qdrant-client is not installed. Run: pip install qdrant-client"
            )

        self.url = url or settings.QDRANT_URL
        self.collection = collection or settings.QDRANT_COLLECTION
        self.embedding_dim = embedding_dim or settings.EMBEDDING_DIM
        self._owns_client = client is None
        self.client = client or QdrantClient(  # type: ignore[misc]
            url=self.url,
            api_key=api_key or settings.QDRANT_API_KEY,
            timeout=10,
        )

    # ── Collection lifecycle ───────────────────────────────────

    def ensure_collection(self) -> None:
        """Create the collection and payload indexes if they do not exist."""
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=qmodels.VectorParams(
                    size=self.embedding_dim,
                    distance=qmodels.Distance.COSINE,
                ),
            )
            logger.info("Created Qdrant collection '%s'", self.collection)

        indexes = (
            ("workspace_id", qmodels.PayloadSchemaType.KEYWORD),
            ("filename", qmodels.PayloadSchemaType.KEYWORD),
            ("doc_id", qmodels.PayloadSchemaType.KEYWORD),
            ("section_path", qmodels.PayloadSchemaType.KEYWORD),
            ("content", qmodels.PayloadSchemaType.TEXT),
        )
        for field_name, schema in indexes:
            try:
                self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field_name,
                    field_schema=schema,
                    wait=True,
                )
            except Exception as exc:  # pragma: no cover - server version differences
                logger.debug("Payload index %s not created: %s", field_name, exc)

    def ping(self) -> bool:
        """Return ``True`` when Qdrant is reachable."""
        try:
            self.client.get_collections()
            return True
        except Exception as exc:
            logger.warning("Qdrant ping failed: %s", exc)
            return False

    # ── Filters & point conversion ─────────────────────────────

    def _filter(
        self,
        workspace_id: str,
        doc_filter: Optional[str] = None,
        exclude_doc_id: Optional[str] = None,
    ) -> Any:
        must = [
            qmodels.FieldCondition(
                key="workspace_id",
                match=qmodels.MatchValue(value=workspace_id),
            )
        ]
        if doc_filter:
            must.append(
                qmodels.FieldCondition(
                    key="filename",
                    match=qmodels.MatchValue(value=doc_filter),
                )
            )

        must_not = []
        if exclude_doc_id:
            must_not.append(
                qmodels.FieldCondition(
                    key="doc_id",
                    match=qmodels.MatchValue(value=exclude_doc_id),
                )
            )
        return qmodels.Filter(must=must, must_not=must_not or None)

    def _query_points(
        self,
        query_embedding: Sequence[float],
        limit: int,
        workspace_id: str,
        doc_filter: Optional[str] = None,
    ) -> List[Any]:
        response = self.client.query_points(
            collection_name=self.collection,
            query=list(query_embedding),
            query_filter=self._filter(workspace_id, doc_filter),
            limit=limit,
            with_payload=True,
        )
        points = getattr(response, "points", response)
        return list(points or [])

    def _scroll(
        self,
        workspace_id: str,
        filename: Optional[str] = None,
        limit: int = 256,
    ) -> List[Any]:
        collected: list[Any] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=self._filter(workspace_id, filename),
                limit=limit,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            collected.extend(points)
            if offset is None:
                break
        return collected

    @staticmethod
    def _payload(point: Any) -> dict:
        return dict(getattr(point, "payload", None) or {})

    # ── Indexing ───────────────────────────────────────────────

    def upsert_chunks(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        doc_id: Optional[str] = None,
        filename: Optional[str] = None,
        workspace_id: Optional[str] = None,
        replace_document: bool = True,
    ) -> int:
        """Upsert chunks with deterministic ids and metadata payloads."""
        if len(chunks) != len(embeddings):
            raise ValueError("Every chunk must have exactly one embedding")
        if not chunks:
            return 0

        workspace = workspace_id or settings.WORKSPACE_ID
        document_id = doc_id or chunks[0].doc_id or sha256_text(
            "".join(chunk.content for chunk in chunks)
        )
        document_name = filename or chunks[0].doc_name
        indexed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        if replace_document:
            # Remove stale chunks from a previous version of this filename while
            # leaving the current document id untouched (idempotent upsert).
            self.client.delete(
                collection_name=self.collection,
                points_selector=self._filter(
                    workspace,
                    doc_filter=document_name,
                    exclude_doc_id=document_id,
                ),
                wait=True,
            )

        points = []
        for chunk, embedding in zip(chunks, embeddings):
            payload = {
                "doc_id": document_id,
                "doc_hash": document_id,
                "filename": document_name,
                "doc_name": chunk.doc_name or document_name,
                "workspace_id": workspace,
                "section_path": chunk.section_path,
                "chunk_index": chunk.chunk_index,
                "total_chunks": chunk.total_chunks,
                "content": chunk.content,
                "content_hash": sha256_text(chunk.content),
                "indexed_at": indexed_at,
            }
            points.append(
                qmodels.PointStruct(
                    id=make_point_id(document_id, chunk.chunk_index),
                    vector=list(embedding),
                    payload=payload,
                )
            )

        for start in range(0, len(points), 64):
            self.client.upsert(
                collection_name=self.collection,
                points=points[start : start + 64],
                wait=True,
            )

        logger.info(
            "Upserted %d chunks for '%s' (workspace=%s, doc_id=%s)",
            len(points),
            document_name,
            workspace,
            document_id[:12],
        )
        return len(points)

    # ── Retrieval ──────────────────────────────────────────────

    def hybrid_search(
        self,
        query: str,
        query_embedding: Sequence[float],
        top_k: int = 20,
        workspace_id: Optional[str] = None,
        doc_filter: Optional[str] = None,
        semantic_weight: float = 0.6,
        bm25_weight: float = 0.4,
        candidate_multiplier: int = 5,
    ) -> List[SearchResult]:
        """Retrieve dense candidates then combine cosine and BM25 scores."""
        workspace = workspace_id or settings.WORKSPACE_ID
        candidate_limit = max(top_k * candidate_multiplier, top_k)
        points = self._query_points(
            query_embedding=query_embedding,
            limit=candidate_limit,
            workspace_id=workspace,
            doc_filter=doc_filter,
        )
        if not points:
            return []

        terms = _tokenize(query)
        payloads = [self._payload(point) for point in points]
        documents = [payload.get("content", "") for payload in payloads]
        doc_lengths = [len(_tokenize(document)) for document in documents]
        average_length = sum(doc_lengths) / max(len(doc_lengths), 1)
        document_frequency = {
            term: sum(1 for document in documents if term in set(_tokenize(document)))
            for term in set(terms)
        }

        semantic_scores = [float(getattr(point, "score", 0.0) or 0.0) for point in points]
        bm25_scores = [
            _bm25(terms, document, average_length, len(documents), document_frequency)
            for document in documents
        ]
        normalized_semantic = _minmax(semantic_scores)
        normalized_bm25 = _minmax(bm25_scores)

        results: list[SearchResult] = []
        for point, payload, semantic, bm25, norm_semantic, norm_bm25 in zip(
            points,
            payloads,
            semantic_scores,
            bm25_scores,
            normalized_semantic,
            normalized_bm25,
        ):
            results.append(
                SearchResult(
                    chunk_id=str(point.id),
                    doc_name=payload.get("doc_name") or payload.get("filename", ""),
                    content=payload.get("content", ""),
                    semantic_score=round(semantic, 4),
                    bm25_score=round(bm25, 4),
                    hybrid_score=round(
                        semantic_weight * norm_semantic + bm25_weight * norm_bm25, 4
                    ),
                    section_path=payload.get("section_path", ""),
                    filename=payload.get("filename", ""),
                    doc_id=payload.get("doc_id", ""),
                    workspace_id=payload.get("workspace_id", workspace),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    metadata=payload,
                )
            )

        results.sort(key=lambda result: result.hybrid_score, reverse=True)
        return results[:top_k]

    # ── Administration ─────────────────────────────────────────

    def get_document_hash(
        self, filename: str, workspace_id: Optional[str] = None
    ) -> Optional[str]:
        """Return the stored SHA-256 for a filename, if present."""
        workspace = workspace_id or settings.WORKSPACE_ID
        try:
            points = self._scroll(workspace, filename=filename, limit=1)
        except Exception as exc:
            logger.warning("Could not read document hash: %s", exc)
            return None
        if not points:
            return None
        payload = self._payload(points[0])
        return payload.get("doc_hash") or payload.get("doc_id")

    def list_documents(self, workspace_id: Optional[str] = None) -> List[dict]:
        """Aggregate indexed chunks into a document list."""
        workspace = workspace_id or settings.WORKSPACE_ID
        try:
            points = self._scroll(workspace)
        except Exception as exc:
            logger.warning("Could not list documents: %s", exc)
            return []

        aggregated: dict[str, dict] = {}
        for point in points:
            payload = self._payload(point)
            filename = payload.get("filename") or payload.get("doc_name") or "unknown"
            entry = aggregated.setdefault(
                filename,
                {
                    "doc_name": filename,
                    "chunks": 0,
                    "added_at": payload.get("indexed_at"),
                    "doc_id": payload.get("doc_id"),
                    "workspace_id": payload.get("workspace_id", workspace),
                },
            )
            entry["chunks"] += 1
            indexed_at = payload.get("indexed_at") or ""
            if indexed_at > (entry.get("added_at") or ""):
                entry["added_at"] = indexed_at

        return sorted(
            aggregated.values(),
            key=lambda entry: entry.get("added_at") or "",
            reverse=True,
        )

    def delete_document(
        self, filename: str, workspace_id: Optional[str] = None
    ) -> int:
        """Delete every chunk for a filename. Returns the deleted count."""
        workspace = workspace_id or settings.WORKSPACE_ID
        selector = self._filter(workspace, doc_filter=filename)
        try:
            count = int(self.client.count(
                collection_name=self.collection,
                count_filter=selector,
                exact=True,
            ).count)
            if count:
                self.client.delete(
                    collection_name=self.collection,
                    points_selector=selector,
                    wait=True,
                )
            return count
        except Exception as exc:
            logger.warning("Could not delete '%s': %s", filename, exc)
            return 0

    def count(self, workspace_id: Optional[str] = None) -> int:
        """Return the number of indexed chunks in a workspace."""
        workspace = workspace_id or settings.WORKSPACE_ID
        try:
            return int(self.client.count(
                collection_name=self.collection,
                count_filter=self._filter(workspace),
                exact=True,
            ).count)
        except Exception as exc:
            logger.warning("Could not count chunks: %s", exc)
            return 0


# ── Module-level default store & compatibility API ─────────────

_store: Optional[QdrantVectorStore] = None


def get_store() -> QdrantVectorStore:
    """Return the process-wide Qdrant store, creating it on first use."""
    global _store
    if _store is None:
        _store = QdrantVectorStore()
    return _store


def set_store(store: Optional[QdrantVectorStore]) -> None:
    """Replace the process-wide store (used by tests and workers)."""
    global _store
    _store = store


def init_store() -> None:
    """Initialise SQLite feedback tables and the Qdrant collection."""
    Path("data").mkdir(exist_ok=True)
    _init_feedback_tables()
    get_store().ensure_collection()
    logger.info(
        "Vector store initialised (Qdrant collection=%s)",
        get_store().collection,
    )


def store_chunks(
    chunks: Sequence[Chunk],
    embeddings: Sequence[Sequence[float]],
    doc_id: Optional[str] = None,
    filename: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> int:
    """Compatibility wrapper around :meth:`QdrantVectorStore.upsert_chunks`."""
    return get_store().upsert_chunks(
        chunks,
        embeddings,
        doc_id=doc_id,
        filename=filename,
        workspace_id=workspace_id,
    )


def hybrid_search(
    query: str,
    query_embedding: Sequence[float],
    top_k: int = 20,
    doc_filter: Optional[str] = None,
    workspace_id: Optional[str] = None,
    semantic_weight: float = 0.6,
    bm25_weight: float = 0.4,
) -> List[SearchResult]:
    """Compatibility wrapper around :meth:`QdrantVectorStore.hybrid_search`."""
    return get_store().hybrid_search(
        query,
        query_embedding,
        top_k=top_k,
        workspace_id=workspace_id,
        doc_filter=doc_filter,
        semantic_weight=semantic_weight,
        bm25_weight=bm25_weight,
    )


def list_documents(workspace_id: Optional[str] = None) -> List[dict]:
    return get_store().list_documents(workspace_id)


def delete_document(filename: str, workspace_id: Optional[str] = None) -> int:
    return get_store().delete_document(filename, workspace_id)


def get_document_hash(filename: str, workspace_id: Optional[str] = None) -> Optional[str]:
    return get_store().get_document_hash(filename, workspace_id)


# ── SQLite feedback store ──────────────────────────────────────


def _connect() -> sqlite3.Connection:
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def _init_feedback_tables() -> None:
    connection = _connect()
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS feedback (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            question   TEXT,
            answer     TEXT,
            thumbs     TEXT,
            session_id TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS idx_feedback_question ON feedback(question);
        """
    )
    connection.commit()
    connection.close()


def get_stats(workspace_id: Optional[str] = None) -> dict:
    """Return chunk/document counts plus feedback totals."""
    workspace = workspace_id or settings.WORKSPACE_ID
    store = get_store()
    total_chunks = store.count(workspace)
    documents = store.list_documents(workspace)

    try:
        _init_feedback_tables()
        connection = _connect()
        feedback = connection.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        connection.close()
    except sqlite3.Error:
        feedback = 0

    return {
        "total_chunks": total_chunks,
        "total_documents": len(documents),
        "total_feedback": feedback,
        "workspace_id": workspace,
    }


def save_feedback(
    question: str,
    answer: str,
    thumbs: str,
    session_id: str = "",
) -> None:
    _init_feedback_tables()
    connection = _connect()
    connection.execute(
        "INSERT INTO feedback (question,answer,thumbs,session_id) VALUES (?,?,?,?)",
        (question, answer[:200], thumbs, session_id),
    )
    connection.commit()
    connection.close()


def get_top_questions(limit: int = 10) -> List[dict]:
    _init_feedback_tables()
    connection = _connect()
    rows = connection.execute(
        """
        SELECT question, COUNT(*) AS cnt,
               SUM(CASE WHEN thumbs='up' THEN 1 ELSE 0 END),
               SUM(CASE WHEN thumbs='down' THEN 1 ELSE 0 END)
        FROM feedback
        GROUP BY question
        ORDER BY cnt DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    connection.close()
    return [
        {
            "question": row[0],
            "count": row[1],
            "thumbs_up": row[2],
            "thumbs_down": row[3],
        }
        for row in rows
    ]
