# Company Brain

**A production-grade internal RAG knowledge base.**

Company Brain ingests company documents, keeps the structure of those documents intact, and answers questions with grounded citations. The retrieval stack combines persistent **Qdrant** vector search, **BM25** keyword scoring, **cross-encoder reranking**, **Redis caching**, and stage-by-stage telemetry.

## 🚀 Key Features

- **Markdown-aware ingestion** — PDFs are converted with `pymupdf4llm`; headers, lists, and tables survive parsing.
- **Header-aware chunking** — chunks split on `#`, `##`, and `###` boundaries, stay under `max_chars=1200`, carry a 150-character overlap, and are prefixed with their hierarchy (for example `[Policy > Leave > Sick Leave]`).
- **SHA-256 idempotency** — re-uploading the exact same file is detected and skipped; deterministic point ids (`uuid5(doc_id:chunk_index)`) make re-indexing overwrite old chunks cleanly.
- **Persistent Qdrant hybrid retrieval** — dense cosine search (`BAAI/bge-small-en-v1.5`, normalised, batch size 32) plus BM25 keyword scoring over the candidate pool.
- **Two-stage retrieval** — top 20 hybrid candidates are reranked down to the top 4 with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Confidence guardrail** — if the top cross-encoder score is below `RERANK_SCORE_THRESHOLD`, the LLM is never called and the API returns a grounded “I don't know based on the uploaded documents.”
- **Two-layer Redis cache** — normalised query embeddings (24h) and final grounded responses (1h), invalidated atomically through `corpus_ver:{workspace_id}`.
- **Observability** — every query writes a JSONL trace with per-stage latency, cache status, token counts, and estimated USD cost. `GET /metrics` exposes cache hit rate, retrieval+rerank latency (target `<200ms`), and cumulative cost.
- **Offline tests & retrieval evals** — mocked Qdrant/Redis unit tests plus a golden-dataset benchmark for Recall@20, Precision@4, MRR, and p95 latency.

## 🧠 Architecture

```text
                         ┌──────────────────────────────┐
                         │        Redis (cache)         │
                         │  corpus_ver / embeddings /   │
                         │       responses / metrics    │
                         └──────────────▲───────────────┘
                                        │
User ──► FastAPI ──► response cache ────┤
            │                           │
            │                     embedding cache
            ▼                           │
   Query embedding ◄────────────────────┘
            │
            ▼
   Qdrant dense search ──► Top N candidates ──► BM25 scoring ──► Top 20
                                                                  │
                                                                  ▼
                                                   Cross-encoder reranker
                                                                  │
                                             top score < threshold ?
                                                    │ yes             │ no
                                                    ▼                 ▼
                                          grounded "I don't know"  LLM generation
                                                                      │
                                                                      ▼
                                                        Answer + citations + trace

Ingestion:
PDF ──► pymupdf4llm ─┐
MD/TXT ──────────────┴──► Markdown ──► header-aware chunks ──► batched embeddings
                                                                    │
                                                                    ▼
                                                     Qdrant upsert (deterministic ids)
                                                                    │
                                                                    ▼
                                                     corpus_ver:{workspace}++
```

## 🛠️ Technology Stack

| Layer | Technology |
|---|---|
| API | FastAPI, Uvicorn, Gunicorn |
| Vector database | Qdrant (`qdrant/qdrant:latest`) |
| Cache | Redis 7 (`redis:7-alpine`) |
| Embeddings | `sentence-transformers` + `BAAI/bge-small-en-v1.5` |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Document parsing | PyMuPDF + `pymupdf4llm` |
| UI | Streamlit + built-in FastAPI dashboard |
| Bot | Telegram Bot API via `httpx` |
| Tests / evals | `pytest`, golden-dataset benchmark |

## 📁 Project Structure

```text
company-brain/
├── api/
│   └── main.py                 # FastAPI endpoints, health, metrics, dashboard
├── ingestion/
│   ├── parser.py               # PDF/Markdown parsing + SHA-256 fingerprints
│   ├── chunker.py              # header-aware chunking + overlap
│   └── embedder.py             # batched, normalised BGE embeddings
├── retrieval/
│   ├── vector_store.py         # Qdrant hybrid retrieval + SQLite feedback
│   ├── reranker.py             # cross-encoder + confidence guardrail
│   ├── cache.py                # two-layer Redis cache
│   └── rag_pipeline.py         # grounded generation + token accounting
├── bot/
│   └── telegram_bot.py         # Telegram interface
├── evals/
│   ├── evaluate_rag.py         # Recall@20 / Precision@4 / MRR / p95 benchmark
│   └── golden_dataset.json     # sample documents + graded questions
├── tests/
│   ├── conftest.py             # offline Qdrant/Redis fixtures
│   ├── fakes.py                # in-memory Qdrant/Redis fakes
│   └── test_brain.py           # unit + API integration tests
├── telemetry.py                # JSONL tracing + metric aggregation
├── config.py                   # typed Pydantic settings
├── docker-compose.yml          # Qdrant + Redis + API + Telegram bot
├── Dockerfile
└── streamlit_app.py
```

## 🐳 Docker Setup

The full stack is orchestrated with healthchecked dependencies:

1. **Configure environment**
   ```bash
   cp .env.example .env
   # Add one LLM key, for example:
   # GROQ_API_KEY=your_key
   ```

2. **Start Qdrant, Redis, the API, and the Telegram bot**
   ```bash
   docker compose up -d --build
   ```

3. **Verify dependencies**
   ```bash
   curl http://localhost:8000/health
   # {"status":"ok","dependencies":{"qdrant":"ok","redis":"ok"}, ...}
   ```

4. **Open the dashboard**
   - FastAPI dashboard: http://localhost:8000
   - Qdrant UI: http://localhost:6333/dashboard

The API waits for Qdrant and Redis to become healthy. The Telegram bot waits for the API to become healthy. Persistent volumes `qdrant_data` and `redis_data` survive container restarts.

## 💻 Local Development

```bash
# Start dependencies only
docker compose up -d qdrant redis

pip install -r requirements.txt
cp .env.example .env

# API
uvicorn api.main:app --reload

# Streamlit UI (optional)
streamlit run streamlit_app.py
```

Qdrant defaults to `http://localhost:6333` and Redis to `redis://localhost:6379/0`.

## 🔌 API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Qdrant + Redis connectivity, document/chunk counts |
| `GET` | `/metrics` | Cache hit rate, latency, tokens, cumulative USD cost |
| `POST` | `/ingest/text` | Ingest Markdown/text with SHA-256 idempotency |
| `POST` | `/ingest/file` | Ingest PDF/Markdown/TXT (multipart) |
| `POST` | `/chat` | Hybrid retrieval → rerank → guardrail → grounded answer |
| `GET` | `/documents` | List indexed documents for a workspace |
| `DELETE` | `/documents/{doc_name}` | Delete a document and invalidate cache |
| `POST` | `/feedback` | Store thumbs-up/down feedback |
| `DELETE` | `/sessions/{session_id}` | Clear conversation memory |
| `GET` | `/` | Built-in HTML dashboard |

All retrieval endpoints accept an optional `workspace_id`; it defaults to `WORKSPACE_ID`.

## ⚙️ Configuration

| Variable | Default | Purpose |
|---|---|---|
| `QDRANT_URL` | `http://localhost:6333` | Qdrant HTTP endpoint |
| `QDRANT_COLLECTION` | `company_brain` | Collection name |
| `QDRANT_API_KEY` | unset | Optional Qdrant Cloud key |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model |
| `EMBEDDING_DIM` | `384` | Vector dimension |
| `EMBED_BATCH_SIZE` | `32` | Embedding batch size |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder |
| `RERANK_SCORE_THRESHOLD` | `0.15` | Minimum top score to call the LLM |
| `INITIAL_TOP_K` | `20` | Hybrid candidate depth |
| `FINAL_TOP_K` | `4` | Context chunks sent to the LLM |
| `MAX_CHARS` | `1200` | Maximum chunk size |
| `CHUNK_OVERLAP` | `150` | Chunk overlap |
| `CACHE_EMBEDDING_TTL_SECONDS` | `86400` | Query embedding TTL |
| `CACHE_RESPONSE_TTL_SECONDS` | `3600` | Grounded response TTL |

## 🔬 Telemetry & Metrics

Every query appends one line to `logs/rag_traces.jsonl`:

```json
{
  "question": "How many sick leave days do employees get?",
  "workspace_id": "default",
  "cache_hit": false,
  "embed_ms": 18.2,
  "qdrant_ms": 14.7,
  "rerank_ms": 42.1,
  "llm_ms": 611.4,
  "total_ms": 690.3,
  "top_rerank_score": 7.42,
  "prompt_tokens": 1450,
  "completion_tokens": 95,
  "cost_usd": 0.00093,
  "status": "ok"
}
```

`GET /metrics` returns:

```json
{
  "cache": {"hits": 42, "misses": 8, "hit_rate": 0.84},
  "latency_ms": {
    "avg_retrieval_rerank": 73.4,
    "p95_retrieval_rerank": 151.8,
    "target_retrieval_rerank": 200,
    "within_target": true
  },
  "tokens": {"prompt": 18400, "completion": 1300, "total": 19700},
  "cumulative_cost_usd": 0.0121,
  "status_counts": {"ok": 48, "no_context": 2}
}
```

## 📊 Retrieval Evaluation

`evals/evaluate_rag.py` indexes a sample corpus, runs a golden question set, and reports metrics before and after reranking.

```bash
python evals/evaluate_rag.py --index
```

Example output (saved to `evals/results.md`):

| Metric | Before rerank | After rerank |
|---|---:|---:|
| Recall@20 | 0.8571 | 0.8571 |
| Precision@4 | 0.2143 | 0.4286 |
| MRR | 0.4048 | 0.8571 |
| p95 latency (ms) | 41.20 | 96.80 |

Relevance is judged by `relevant_sections`, `relevant_keywords`, or explicit `relevant_chunk_ids` in `evals/golden_dataset.json`. Latency includes query embedding; the *after* column adds cross-encoder reranking.

## 🧪 Testing

The test suite is fully offline. Qdrant and Redis are replaced with in-memory fakes, and model downloads are avoided.

```bash
pytest tests/ -v
```

Coverage includes Markdown chunking and header paths, SHA-256 idempotency, deterministic Qdrant ids, workspace filtering, re-index cleanup, Redis invalidation/metrics, reranker fallback, telemetry aggregation, and API integration.

## 🔐 Grounding & Guardrails

1. Retrieval is scoped by `workspace_id` at the Qdrant filter level.
2. The top cross-encoder score must exceed `RERANK_SCORE_THRESHOLD`.
3. The LLM receives only the top 4 chunks and is instructed to answer exclusively from them.
4. A no-context result never calls the LLM, saving tokens and preventing hallucinations.
5. Corpus-version cache keys guarantee stale answers disappear the moment documents change.
