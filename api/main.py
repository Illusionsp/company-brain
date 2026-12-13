"""FastAPI application for the Company Brain RAG system.

Pipeline: Redis lookups → batched query embedding → Qdrant hybrid retrieval →
cross-encoder reranking → confidence guardrail → grounded LLM answer.  Every
query emits a JSONL trace and the ``/metrics`` endpoint exposes operational
aggregates.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from config import settings
from ingestion.chunker import chunk_markdown_document
from ingestion.embedder import embed_texts
from ingestion.parser import parse_document, parse_text, sha256_bytes
from retrieval.cache import get_cache
from retrieval.rag_pipeline import (
    NO_CONTEXT_ANSWER,
    clear_session,
    generate_answer_with_usage,
    session_signature,
    session_turns,
)
from retrieval.reranker import is_confident, rerank_with_metadata
from retrieval.vector_store import (
    get_stats,
    get_store,
    get_top_questions,
    list_documents,
    save_feedback,
)
from telemetry import RAGTracer, aggregate_metrics

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    Path("data").mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    try:
        get_store().ensure_collection()
    except Exception as exc:  # pragma: no cover - depends on infrastructure
        logger.warning("Qdrant not ready at startup: %s", exc)
    logger.info(
        "Company Brain | AI: %s | Embed: %s | Qdrant: %s | Redis: %s",
        settings.ai_provider(),
        settings.EMBEDDING_MODEL,
        settings.QDRANT_URL,
        settings.REDIS_URL,
    )
    yield


app = FastAPI(title=settings.APP_TITLE, version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

cache = get_cache()
tracer = RAGTracer()


# ── Request / response models ──────────────────────────────────


class ChatRequest(BaseModel):
    question: str
    session_id: Optional[str] = "default"
    top_k: int = settings.FINAL_TOP_K
    doc_filter: Optional[str] = None
    workspace_id: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]
    used_chunks: List[dict]
    session_id: str
    turns: int
    status: str = "ok"
    cached: bool = False
    top_rerank_score: float = 0.0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class IngestRequest(BaseModel):
    content: str
    doc_name: str
    workspace_id: Optional[str] = None


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    thumbs: str
    session_id: Optional[str] = ""


# ── Helpers ────────────────────────────────────────────────────


def _workspace(value: Optional[str]) -> str:
    return value or settings.WORKSPACE_ID


def _serialize_chunks(chunks: list) -> list[dict]:
    return [
        {
            "chunk_id": chunk.chunk_id,
            "doc_name": chunk.doc_name,
            "filename": chunk.filename,
            "section_path": chunk.section_path,
            "content": chunk.content,
            "semantic_score": chunk.semantic_score,
            "bm25_score": chunk.bm25_score,
            "hybrid_score": chunk.hybrid_score,
            "rerank_score": chunk.rerank_score,
        }
        for chunk in chunks
    ]


def _ingest_response(
    *,
    doc_name: str,
    doc_id: str,
    workspace: str,
    chunks: int,
    idempotent: bool,
    size_bytes: int,
) -> dict:
    return {
        "status": "skipped" if idempotent else "success",
        "doc_name": doc_name,
        "doc_id": doc_id,
        "workspace_id": workspace,
        "chunks": chunks,
        "file_size": f"{size_bytes / 1024:.1f} KB",
        "idempotent": idempotent,
        "message": (
            f"'{doc_name}' is already indexed (SHA-256 match); indexing skipped."
            if idempotent
            else f"'{doc_name}' indexed and ready to query."
        ),
    }


def _trace_no_context(
    *,
    question: str,
    workspace: str,
    session: str,
    started: float,
    embed_ms: float,
    qdrant_ms: float,
    rerank_ms: float,
    top_score: float,
    candidates: int,
    used_chunks: int,
    cached: bool = False,
) -> dict:
    response = {
        "answer": NO_CONTEXT_ANSWER,
        "sources": [],
        "used_chunks": [],
        "session_id": session,
        "turns": session_turns(session),
        "status": "no_context",
        "cached": cached,
        "top_rerank_score": round(top_score, 4),
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        "cost_usd": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }
    tracer.log(
        {
            "question": question,
            "workspace_id": workspace,
            "session_id": session,
            "cache_hit": cached,
            "embed_ms": round(embed_ms, 2),
            "qdrant_ms": round(qdrant_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
            "llm_ms": 0.0,
            "total_ms": response["latency_ms"],
            "top_rerank_score": response["top_rerank_score"],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
            "status": "no_context",
            "candidates": candidates,
            "used_chunks": used_chunks,
        }
    )
    return response


# ── Health & metrics ───────────────────────────────────────────


@app.get("/health")
async def health():
    try:
        store = get_store()
        qdrant_ok = store.ping()
    except Exception:
        qdrant_ok = False
    redis_ok = cache.ping()
    try:
        stats = get_stats()
    except Exception:
        stats = {"total_documents": 0, "total_chunks": 0, "total_feedback": 0}

    healthy = qdrant_ok and redis_ok
    payload = {
        "status": "ok" if healthy else "degraded",
        "ai_provider": settings.ai_provider(),
        "embedding_model": settings.EMBEDDING_MODEL,
        "reranker_model": settings.RERANKER_MODEL,
        "retrieval": "qdrant_dense_bm25_hybrid",
        "qdrant": "ok" if qdrant_ok else "unavailable",
        "redis": "ok" if redis_ok else "unavailable",
        "dependencies": {
            "qdrant": "ok" if qdrant_ok else "unavailable",
            "redis": "ok" if redis_ok else "unavailable",
        },
        "documents": stats["total_documents"],
        "chunks": stats["total_chunks"],
        "feedback": stats["total_feedback"],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return JSONResponse(status_code=200 if healthy else 503, content=payload)


@app.get("/metrics")
async def metrics():
    records = tracer.read_traces()
    summary = aggregate_metrics(records, cache.get_metrics())
    summary["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return summary


# ── Ingestion ──────────────────────────────────────────────────


@app.post("/ingest/text")
async def ingest_text(req: IngestRequest):
    workspace = _workspace(req.workspace_id)
    try:
        markdown, doc_id = parse_text(req.content, req.doc_name)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    store = get_store()
    if store.get_document_hash(req.doc_name, workspace) == doc_id:
        return _ingest_response(
            doc_name=req.doc_name,
            doc_id=doc_id,
            workspace=workspace,
            chunks=0,
            idempotent=True,
            size_bytes=len(req.content.encode("utf-8")),
        )

    chunks = chunk_markdown_document(
        markdown,
        req.doc_name,
        max_chars=settings.MAX_CHARS,
        overlap=settings.CHUNK_OVERLAP,
        doc_id=doc_id,
    )
    if not chunks:
        raise HTTPException(422, "No content could be extracted")

    embeddings = await embed_texts([chunk.content for chunk in chunks])
    stored = store.upsert_chunks(
        chunks,
        embeddings,
        doc_id=doc_id,
        filename=req.doc_name,
        workspace_id=workspace,
    )
    cache.bump_corpus_version(workspace)
    return _ingest_response(
        doc_name=req.doc_name,
        doc_id=doc_id,
        workspace=workspace,
        chunks=stored,
        idempotent=False,
        size_bytes=len(req.content.encode("utf-8")),
    )


@app.post("/ingest/file")
async def ingest_file(
    file: UploadFile = File(...),
    workspace_id: Optional[str] = Form(None),
):
    workspace = _workspace(workspace_id)
    filename = file.filename or "document"
    data = await file.read()
    if not data:
        raise HTTPException(400, "File is empty")

    doc_id = sha256_bytes(data)
    store = get_store()
    existing_hash = store.get_document_hash(Path(filename).stem, workspace)
    if existing_hash == doc_id:
        return _ingest_response(
            doc_name=Path(filename).stem,
            doc_id=doc_id,
            workspace=workspace,
            chunks=0,
            idempotent=True,
            size_bytes=len(data),
        )

    try:
        parsed = parse_document(filename, data)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    chunks = chunk_markdown_document(
        parsed.markdown,
        parsed.doc_name,
        max_chars=settings.MAX_CHARS,
        overlap=settings.CHUNK_OVERLAP,
        doc_id=parsed.doc_id,
    )
    if not chunks:
        raise HTTPException(422, "No text found in file")

    embeddings = await embed_texts([chunk.content for chunk in chunks])
    stored = store.upsert_chunks(
        chunks,
        embeddings,
        doc_id=parsed.doc_id,
        filename=parsed.doc_name,
        workspace_id=workspace,
    )
    cache.bump_corpus_version(workspace)
    return _ingest_response(
        doc_name=parsed.doc_name,
        doc_id=parsed.doc_id,
        workspace=workspace,
        chunks=stored,
        idempotent=False,
        size_bytes=parsed.size_bytes,
    )


# ── Chat ───────────────────────────────────────────────────────


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty")

    started = time.perf_counter()
    workspace = _workspace(req.workspace_id)
    session = req.session_id or "default"
    scope = session_signature(session) if session_turns(session) else ""

    # Layer 2: final grounded response cache.
    cached = cache.get_response(workspace, req.question, scope=scope)
    if cached:
        cache.record_hit()
        total_ms = round((time.perf_counter() - started) * 1000, 2)
        tracer.log(
            {
                "question": req.question,
                "workspace_id": workspace,
                "session_id": session,
                "cache_hit": True,
                "embed_ms": 0.0,
                "qdrant_ms": 0.0,
                "rerank_ms": 0.0,
                "llm_ms": 0.0,
                "total_ms": total_ms,
                "top_rerank_score": float(cached.get("top_rerank_score", 0.0)),
                "prompt_tokens": int(cached.get("prompt_tokens", 0)),
                "completion_tokens": int(cached.get("completion_tokens", 0)),
                "total_tokens": int(cached.get("prompt_tokens", 0))
                + int(cached.get("completion_tokens", 0)),
                "cost_usd": float(cached.get("cost_usd", 0.0)),
                "status": cached.get("status", "ok"),
                "candidates": int(cached.get("candidates", 0)),
                "used_chunks": len(cached.get("used_chunks", [])),
            }
        )
        return ChatResponse(
            answer=cached.get("answer", NO_CONTEXT_ANSWER),
            sources=cached.get("sources", []),
            used_chunks=cached.get("used_chunks", []),
            session_id=session,
            turns=session_turns(session),
            status=cached.get("status", "ok"),
            cached=True,
            top_rerank_score=float(cached.get("top_rerank_score", 0.0)),
            latency_ms=total_ms,
            cost_usd=float(cached.get("cost_usd", 0.0)),
            prompt_tokens=int(cached.get("prompt_tokens", 0)),
            completion_tokens=int(cached.get("completion_tokens", 0)),
        )

    cache.record_miss()

    # Layer 1: normalised query-embedding cache.
    embed_started = time.perf_counter()
    query_embedding = cache.get_query_embedding(workspace, req.question)
    if query_embedding is None:
        vectors = await embed_texts([req.question])
        query_embedding = vectors[0]
        cache.set_query_embedding(workspace, req.question, query_embedding)
    embed_ms = (time.perf_counter() - embed_started) * 1000

    try:
        # Stage 1: Qdrant dense retrieval plus BM25 hybrid scoring.
        qdrant_started = time.perf_counter()
        candidates = get_store().hybrid_search(
            query=req.question,
            query_embedding=query_embedding,
            top_k=settings.INITIAL_TOP_K,
            workspace_id=workspace,
            doc_filter=req.doc_filter,
        )
        qdrant_ms = (time.perf_counter() - qdrant_started) * 1000

        if not candidates:
            response = _trace_no_context(
                question=req.question,
                workspace=workspace,
                session=session,
                started=started,
                embed_ms=embed_ms,
                qdrant_ms=qdrant_ms,
                rerank_ms=0.0,
                top_score=0.0,
                candidates=0,
                used_chunks=0,
            )
            cache.set_response(
                workspace,
                req.question,
                {
                    **response,
                    "candidates": 0,
                },
                scope=scope,
            )
            return ChatResponse(**response)

        # Stage 2: cross-encoder reranking + confidence guardrail.
        rerank_started = time.perf_counter()
        outcome = rerank_with_metadata(
            req.question,
            candidates,
            top_k=max(1, min(req.top_k, settings.FINAL_TOP_K)),
        )
        rerank_ms = (time.perf_counter() - rerank_started) * 1000

        if outcome.used_cross_encoder and not is_confident(outcome.top_score):
            response = _trace_no_context(
                question=req.question,
                workspace=workspace,
                session=session,
                started=started,
                embed_ms=embed_ms,
                qdrant_ms=qdrant_ms,
                rerank_ms=rerank_ms,
                top_score=outcome.top_score,
                candidates=len(candidates),
                used_chunks=0,
            )
            cache.set_response(
                workspace,
                req.question,
                {**response, "candidates": len(candidates)},
                scope=scope,
            )
            return ChatResponse(**response)

        # Stage 3: grounded generation.
        llm_started = time.perf_counter()
        generation = await generate_answer_with_usage(
            req.question,
            outcome.results,
            session,
        )
        llm_ms = (time.perf_counter() - llm_started) * 1000

        sources = list(
            dict.fromkeys(
                chunk.filename or chunk.doc_name for chunk in outcome.results
            )
        )
        used_chunks = _serialize_chunks(outcome.results)
        total_ms = round((time.perf_counter() - started) * 1000, 2)

        response_payload = {
            "answer": generation.answer,
            "sources": sources,
            "used_chunks": used_chunks,
            "session_id": session,
            "turns": session_turns(session),
            "status": generation.status,
            "cached": False,
            "top_rerank_score": round(outcome.top_score, 4),
            "latency_ms": total_ms,
            "cost_usd": generation.cost_usd,
            "prompt_tokens": generation.prompt_tokens,
            "completion_tokens": generation.completion_tokens,
        }

        cache.set_response(
            workspace,
            req.question,
            {
                **response_payload,
                "candidates": len(candidates),
            },
            scope=scope,
        )

        tracer.log(
            {
                "question": req.question,
                "workspace_id": workspace,
                "session_id": session,
                "cache_hit": False,
                "embed_ms": round(embed_ms, 2),
                "qdrant_ms": round(qdrant_ms, 2),
                "rerank_ms": round(rerank_ms, 2),
                "llm_ms": round(llm_ms, 2),
                "total_ms": total_ms,
                "top_rerank_score": response_payload["top_rerank_score"],
                "prompt_tokens": generation.prompt_tokens,
                "completion_tokens": generation.completion_tokens,
                "total_tokens": generation.total_tokens,
                "cost_usd": generation.cost_usd,
                "status": generation.status,
                "provider": generation.provider,
                "model": generation.model,
                "candidates": len(candidates),
                "used_chunks": len(outcome.results),
            }
        )
        return ChatResponse(**response_payload)

    except Exception as exc:
        logger.exception("Chat pipeline failed")
        total_ms = round((time.perf_counter() - started) * 1000, 2)
        tracer.log(
            {
                "question": req.question,
                "workspace_id": workspace,
                "session_id": session,
                "cache_hit": False,
                "embed_ms": round(embed_ms, 2),
                "qdrant_ms": 0.0,
                "rerank_ms": 0.0,
                "llm_ms": 0.0,
                "total_ms": total_ms,
                "top_rerank_score": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
                "status": "error",
                "error": str(exc),
            }
        )
        raise HTTPException(
            status_code=503,
            detail="Retrieval service unavailable. Check Qdrant and Redis.",
        ) from exc


# ── Documents, feedback, sessions ──────────────────────────────


@app.get("/documents")
async def documents(workspace_id: Optional[str] = Query(None)):
    workspace = _workspace(workspace_id)
    return {
        "documents": list_documents(workspace),
        "stats": get_stats(workspace),
    }


@app.delete("/documents/{doc_name}")
async def remove_doc(
    doc_name: str,
    workspace_id: Optional[str] = Query(None),
):
    workspace = _workspace(workspace_id)
    removed = get_store().delete_document(doc_name, workspace)
    if removed == 0:
        raise HTTPException(404, f"'{doc_name}' not found")
    cache.bump_corpus_version(workspace)
    return {
        "deleted": doc_name,
        "chunks_removed": removed,
        "workspace_id": workspace,
    }


@app.post("/feedback")
async def feedback(req: FeedbackRequest):
    if req.thumbs not in ("up", "down"):
        raise HTTPException(400, "thumbs must be 'up' or 'down'")
    save_feedback(req.question, req.answer, req.thumbs, req.session_id or "")
    return {"status": "saved"}


@app.delete("/sessions/{session_id}")
async def clear(session_id: str):
    clear_session(session_id)
    return {"cleared": session_id}


# ── Dashboard ──────────────────────────────────────────────────


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    stats = get_stats()
    docs = list_documents()
    top_questions = get_top_questions(8)
    provider = settings.ai_provider()

    ai_ok = provider != "none"
    ai_color = "#0F6E56" if ai_ok else "#854F0B"
    ai_bg = "#E1F5EE" if ai_ok else "#FAEEDA"
    ai_label = (
        f"✅ {provider.capitalize()}"
        if ai_ok
        else "⚠️ No AI key — set GROQ_API_KEY in .env"
    )

    doc_rows = "".join(
        [
            f"<tr><td>{doc['doc_name']}</td>"
            f"<td style='text-align:center'>{doc['chunks']}</td>"
            f"<td style='color:#64748b;font-size:12px'>{(doc['added_at'] or '')[:16]}</td>"
            f"<td><button class='del' onclick=\"delDoc('{doc['doc_name']}')\">🗑 Remove</button></td></tr>"
            for doc in docs
        ]
    ) or (
        "<tr><td colspan='4' style='text-align:center;color:#94a3b8;padding:20px'>"
        "No documents yet — upload one below</td></tr>"
    )

    question_rows = "".join(
        [
            f"<tr><td>{item['question'][:70]}</td>"
            f"<td style='text-align:center'>{item['count']}</td>"
            f"<td style='text-align:center;color:#16a34a'>👍 {item['thumbs_up']}</td>"
            f"<td style='text-align:center;color:#dc2626'>👎 {item['thumbs_down']}</td></tr>"
            for item in top_questions
        ]
    ) or (
        "<tr><td colspan='4' style='text-align:center;color:#94a3b8;padding:20px'>"
        "No feedback yet</td></tr>"
    )

    no_key_banner = (
        ""
        if ai_ok
        else """
    <div style="background:#FAEEDA;border:1px solid #F0C4B4;border-radius:10px;padding:14px 18px;margin-bottom:20px;font-size:13px;color:#854F0B">
      ⚠️ <strong>No AI key configured.</strong> Add <code>GROQ_API_KEY=your_key</code> to your .env file.
      Get a free key at <a href="https://console.groq.com" target="_blank" style="color:#854F0B">console.groq.com</a>
    </div>"""
    )

    return f"""<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{settings.APP_TITLE}</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:system-ui,sans-serif;background:#f8fafc;color:#1e293b}}
.wrap{{max-width:1100px;margin:0 auto;padding:32px 20px}}
h1{{font-size:26px;font-weight:700}}
h2{{font-size:17px;font-weight:600;margin-bottom:14px;color:#1e293b}}
.sub{{color:#64748b;margin-top:4px;font-size:14px}}
.badges{{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}}
.badge{{padding:4px 12px;border-radius:20px;font-size:12px;font-weight:500}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:14px;margin:24px 0}}
.stat{{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:18px;text-align:center}}
.stat-n{{font-size:30px;font-weight:700;color:#2563eb}}.stat-l{{font-size:12px;color:#64748b;margin-top:3px}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:22px;margin-bottom:20px}}
.row{{display:flex;gap:10px;margin-bottom:12px}}
input,textarea{{flex:1;padding:11px 14px;border:1px solid #e2e8f0;border-radius:9px;font-size:14px;outline:none;font-family:inherit}}
input:focus,textarea:focus{{border-color:#2563eb;box-shadow:0 0 0 3px #dbeafe}}
.btn{{background:#2563eb;color:#fff;border:none;padding:11px 22px;border-radius:9px;cursor:pointer;font-size:14px;font-weight:500;white-space:nowrap}}
.btn:hover{{background:#1d4ed8}}.btn-sm{{padding:6px 14px;font-size:12px;border-radius:7px}}
.del{{background:#fee2e2;color:#dc2626;border:none;padding:5px 12px;border-radius:6px;cursor:pointer;font-size:12px}}
.answer-box{{display:none;background:#f0fdf4;border:1px solid #bbf7d0;border-radius:10px;padding:18px;margin-top:14px;line-height:1.75;font-size:14px}}
.sources{{margin-top:10px;font-size:12px;color:#64748b;border-top:1px solid #d1fae5;padding-top:8px}}
.fb-row{{display:flex;gap:8px;align-items:center;margin-top:10px}}
.fb-btn{{background:none;border:1px solid #e2e8f0;border-radius:7px;padding:4px 12px;cursor:pointer;font-size:14px}}
.fb-btn:hover{{background:#f1f5f9}}
.chunks-area{{margin-top:14px}}
.chunk{{background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:12px;margin-bottom:8px;font-size:12px}}
.chunk-top{{display:flex;justify-content:space-between;margin-bottom:6px;font-weight:500;font-size:12px}}
.chunk-scores{{color:#94a3b8;font-size:11px;margin-bottom:5px}}
.chunk-text{{color:#64748b;line-height:1.5;max-height:70px;overflow:hidden}}
.pipeline-trace{{background:#eff6ff;border:1px solid #bfdbfe;border-radius:8px;padding:10px 14px;margin-top:10px;font-size:12px;color:#1d4ed8}}
.loading{{color:#64748b;font-style:italic;padding:10px 0;font-size:14px}}
.upload-zone{{border:2px dashed #e2e8f0;border-radius:10px;padding:22px;text-align:center;cursor:pointer;transition:border-color .2s}}
.upload-zone:hover{{border-color:#2563eb}}
.msg{{margin-top:10px;font-size:13px;min-height:18px}}
table{{width:100%;border-collapse:collapse}}
th{{background:#f8fafc;color:#64748b;font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.05em;padding:10px 14px;text-align:left;border-bottom:1px solid #e2e8f0}}
td{{padding:10px 14px;border-bottom:1px solid #f1f5f9;font-size:13px;vertical-align:middle}}
tr:last-child td{{border-bottom:none}}
code{{background:#f1f5f9;padding:1px 6px;border-radius:4px;font-size:12px}}
</style></head><body><div class="wrap">

<div style="margin-bottom:28px">
  <h1>🧠 {settings.APP_TITLE}</h1>
  <p class="sub">Upload SOPs, policies, manuals and FAQs — ask questions and get grounded answers with citations.</p>
  <div class="badges">
    <span class="badge" style="color:{ai_color};background:{ai_bg}">{ai_label}</span>
    <span class="badge" style="color:#185FA5;background:#eff6ff">Embeddings: {settings.EMBEDDING_MODEL}</span>
    <span class="badge" style="color:#854F0B;background:#FAEEDA">Reranker: cross-encoder</span>
    <span class="badge" style="color:#0F5C47;background:#E1F5EE">Qdrant Hybrid + Redis Cache</span>
  </div>
</div>

{no_key_banner}

<div class="stats">
  <div class="stat"><div class="stat-n">{stats['total_documents']}</div><div class="stat-l">Documents</div></div>
  <div class="stat"><div class="stat-n">{stats['total_chunks']}</div><div class="stat-l">Knowledge Chunks</div></div>
  <div class="stat"><div class="stat-n">{stats['total_feedback']}</div><div class="stat-l">Feedback Given</div></div>
  <div class="stat"><div class="stat-n">{'✅' if ai_ok else '❌'}</div><div class="stat-l">AI Connected</div></div>
</div>

<div class="card">
  <h2>💬 Ask a Question</h2>
  <div class="row">
    <input type="text" id="q" placeholder="What is our refund policy? How do I reset my password?" onkeypress="if(event.key==='Enter')ask()">
    <button class="btn" onclick="ask()">Ask</button>
  </div>
  <div id="answer-area"></div>
</div>

<div class="card">
  <h2>📄 Upload Document</h2>
  <div class="upload-zone" onclick="document.getElementById('fi').click()">
    <div style="font-size:28px;margin-bottom:6px">📁</div>
    <span style="color:#2563eb;font-weight:500">Click to upload PDF, TXT, or MD</span>
    <p style="color:#94a3b8;font-size:13px;margin-top:4px">SHA-256 deduplication is automatic</p>
    <input type="file" id="fi" accept=".pdf,.txt,.md" style="display:none" onchange="upload(this)">
  </div>
  <div class="msg" id="umsg"></div>
  <div style="margin-top:16px">
    <p style="font-size:13px;color:#64748b;margin-bottom:8px">Or paste Markdown/text directly:</p>
    <textarea id="tc" placeholder="Paste your document content here..." style="height:90px;resize:vertical;width:100%"></textarea>
    <div class="row" style="margin-top:8px">
      <input type="text" id="dn" placeholder="Document name (e.g. leave-policy)">
      <button class="btn btn-sm" onclick="ingestText()">Add Text</button>
    </div>
  </div>
</div>

<div class="card">
  <h2>📚 Knowledge Base</h2>
  <table><thead><tr><th>Document</th><th style="text-align:center">Chunks</th><th>Added</th><th></th></tr></thead>
  <tbody>{doc_rows}</tbody></table>
</div>

<div class="card">
  <h2>🔥 Most Asked Questions</h2>
  <table><thead><tr><th>Question</th><th style="text-align:center">Times Asked</th><th style="text-align:center">👍</th><th style="text-align:center">👎</th></tr></thead>
  <tbody>{question_rows}</tbody></table>
</div>

</div>

<script>
let lastQ='', lastA='';

async function ask() {{
  const q = document.getElementById('q').value.trim();
  if (!q) return;
  lastQ = q;
  const area = document.getElementById('answer-area');
  area.innerHTML = '<div class="loading">🔍 Embedding query → Qdrant hybrid retrieval → cross-encoder reranking...</div>';

  try {{
    const response = await fetch('/chat', {{
      method:'POST',
      headers:{{'Content-Type':'application/json'}},
      body:JSON.stringify({{question:q,session_id:'web'}})
    }});
    const data = await response.json();

    if (!response.ok) {{
      area.innerHTML = `<div class="answer-box" style="display:block;background:#fef2f2;border-color:#fecaca">❌ ${{data.detail}}</div>`;
      return;
    }}

    lastA = data.answer;
    const sources = data.sources.length
      ? `<div class="sources">📄 <strong>Sources:</strong> ${{data.sources.join(', ')}}</div>`
      : '';
    const chunkHtml = data.used_chunks.map((chunk, index) => `
      <div class="chunk">
        <div class="chunk-top">
          <span>📄 ${{chunk.filename || chunk.doc_name}} — Chunk ${{index + 1}}</span>
          <span style="color:#2563eb">Rerank: ${{Number(chunk.rerank_score).toFixed(3)}}</span>
        </div>
        <div class="chunk-scores">
          Section: ${{chunk.section_path || '—'}} |
          Semantic: ${{Number(chunk.semantic_score).toFixed(3)}} |
          BM25: ${{Number(chunk.bm25_score).toFixed(3)}} |
          Hybrid: ${{Number(chunk.hybrid_score).toFixed(3)}}
        </div>
        <div class="chunk-text">${{chunk.content.slice(0, 240)}}...</div>
      </div>`).join('');

    area.innerHTML = `
      <div class="answer-box" style="display:block">
        ${{data.answer.replace(/\\n/g, '<br>')}}
        ${{sources}}
        <div class="fb-row">
          <span style="font-size:12px;color:#64748b">Was this helpful?</span>
          <button class="fb-btn" onclick="fb('up')">👍</button>
          <button class="fb-btn" onclick="fb('down')">👎</button>
          <span id="fbm" style="font-size:12px;color:#16a34a"></span>
        </div>
      </div>
      <div class="pipeline-trace">
        🔬 <strong>Pipeline:</strong> status=${{data.status}} |
        top_rerank=${{Number(data.top_rerank_score).toFixed(3)}} |
        cached=${{data.cached}} | latency=${{data.latency_ms}}ms |
        cost=$${{Number(data.cost_usd).toFixed(6)}}
      </div>
      <div class="chunks-area">
        <h2 style="margin-top:16px;margin-bottom:10px">📑 Chunks Passed to AI</h2>
        ${{chunkHtml}}
      </div>`;
  }} catch (error) {{
    area.innerHTML = '<div class="answer-box" style="display:block;background:#fef2f2;border-color:#fecaca">❌ Request failed. Is the server running?</div>';
  }}
}}

async function fb(thumbs) {{
  await fetch('/feedback', {{
    method:'POST',
    headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify({{question:lastQ,answer:lastA,thumbs}})
  }});
  document.getElementById('fbm').textContent = thumbs === 'up' ? '✅ Thanks!' : '✅ Noted.';
}}

async function upload(input) {{
  const file = input.files[0];
  if (!file) return;
  const message = document.getElementById('umsg');
  message.style.color = '#64748b';
  message.textContent = `⏳ Uploading ${{file.name}}...`;
  const form = new FormData();
  form.append('file', file);
  const response = await fetch('/ingest/file', {{method:'POST', body:form}});
  const data = await response.json();
  message.style.color = response.ok ? '#16a34a' : '#dc2626';
  message.textContent = response.ok
    ? `✅ ${{data.message}} (${{data.chunks}} chunks)`
    : `❌ ${{data.detail}}`;
  if (response.ok) setTimeout(() => location.reload(), 1500);
}}

async function ingestText() {{
  const content = document.getElementById('tc').value.trim();
  const name = document.getElementById('dn').value.trim();
  if (!content || !name) {{ alert('Please add both text and a document name'); return; }}
  const message = document.getElementById('umsg');
  message.style.color = '#64748b';
  message.textContent = '⏳ Processing text...';
  const response = await fetch('/ingest/text', {{
    method:'POST',
    headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify({{content, doc_name:name}})
  }});
  const data = await response.json();
  message.style.color = response.ok ? '#16a34a' : '#dc2626';
  message.textContent = response.ok ? `✅ ${{data.message}}` : `❌ ${{data.detail}}`;
  if (response.ok) {{
    document.getElementById('tc').value = '';
    document.getElementById('dn').value = '';
    setTimeout(() => location.reload(), 1500);
  }}
}}

async function delDoc(name) {{
  if (!confirm(`Remove '${{name}}' from the knowledge base?`)) return;
  const response = await fetch('/documents/' + encodeURIComponent(name), {{method:'DELETE'}});
  if (response.ok) location.reload();
  else alert('Failed to delete document');
}}
</script></body></html>"""
