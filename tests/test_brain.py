"""Offline unit tests for the upgraded Company Brain RAG stack."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tests.fakes import FakeQdrantClient, FakeRedis


# ── Helpers ────────────────────────────────────────────────────


def make_markdown(topic: str = "Refund Policy", body: str = "Refunds are available for 30 days.") -> str:
    return f"# Policy\n\n## {topic}\n\n{body}\n"


def make_chunks(store, *, doc_id="doc-1", filename="policy", workspace="default", text=None):
    from ingestion.chunker import chunk_markdown_document

    markdown = text or make_markdown()
    chunks = chunk_markdown_document(markdown, filename, max_chars=1200, overlap=150, doc_id=doc_id)
    embeddings = [[1.0, 0.0, 0.0, 0.0] for _ in chunks]
    store.upsert_chunks(
        chunks,
        embeddings,
        doc_id=doc_id,
        filename=filename,
        workspace_id=workspace,
    )
    return chunks


# ── Markdown-aware chunking ────────────────────────────────────


class TestMarkdownChunker:
    def test_empty_returns_empty(self):
        from ingestion.chunker import chunk_markdown_document

        assert chunk_markdown_document("", "doc") == []
        assert chunk_markdown_document("   \n\n", "doc") == []

    def test_header_path_is_prepended(self):
        from ingestion.chunker import chunk_markdown_document

        markdown = (
            "# Policy\n\n## Leave\n\n### Sick Leave\n\n"
            "Employees receive ten paid sick leave days per year.\n"
        )
        chunks = chunk_markdown_document(markdown, "handbook")

        assert len(chunks) == 1
        assert chunks[0].content.startswith("[Policy > Leave > Sick Leave]")
        assert chunks[0].section_path == "Policy > Leave > Sick Leave"
        assert "ten paid sick leave days" in chunks[0].content

    def test_tables_are_kept_intact(self):
        from ingestion.chunker import chunk_markdown_document

        markdown = (
            "# Benefits\n\n## Leave\n\n"
            "| Leave Type | Days |\n| --- | --- |\n"
            "| Sick | 10 |\n| Casual | 5 |\n"
        )
        chunks = chunk_markdown_document(markdown, "benefits")

        assert len(chunks) == 1
        content = chunks[0].content
        assert "| Leave Type | Days |" in content
        assert "| Sick | 10 |" in content
        assert "| Casual | 5 |" in content

    def test_long_sections_split_with_overlap(self):
        from ingestion.chunker import chunk_markdown_document

        paragraphs = "\n\n".join(
            f"Paragraph {index}: " + ("policy detail " * 30) for index in range(12)
        )
        chunks = chunk_markdown_document(
            f"# Policy\n\n{paragraphs}",
            "long-policy",
            max_chars=420,
            overlap=80,
        )

        assert len(chunks) > 1
        assert all(len(chunk.content) <= 440 for chunk in chunks)
        assert all(chunk.content.startswith("[Policy]") for chunk in chunks)

    def test_deterministic_chunk_ids(self):
        from ingestion.chunker import chunk_markdown_document

        markdown = make_markdown(body="A long enough body for deterministic ids.")
        first = chunk_markdown_document(markdown, "doc", doc_id="abc123")
        second = chunk_markdown_document(markdown, "doc", doc_id="abc123")

        assert [chunk.chunk_id for chunk in first] == [
            chunk.chunk_id for chunk in second
        ]
        assert all(chunk.doc_id == "abc123" for chunk in first)

    def test_indices_are_sequential(self):
        from ingestion.chunker import chunk_markdown_document

        markdown = "\n\n".join(
            f"# Section {index}\n\n" + ("word " * 120) for index in range(5)
        )
        chunks = chunk_markdown_document(markdown, "doc", max_chars=300, overlap=40)

        assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
        assert all(chunk.total_chunks == len(chunks) for chunk in chunks)

    def test_legacy_chunk_text_still_works(self):
        from ingestion.chunker import chunk_text

        chunks = chunk_text("A.\n\nB.\n\nC.", "legacy")
        assert len(chunks) >= 1
        assert all(chunk.doc_name == "legacy" for chunk in chunks)


# ── Parsing & hashing ──────────────────────────────────────────


class TestParser:
    def test_sha256_is_stable(self):
        from ingestion.parser import sha256_bytes, sha256_text

        assert sha256_bytes(b"hello") == sha256_bytes(b"hello")
        assert sha256_bytes(b"hello") != sha256_bytes(b"world")
        assert sha256_text("hello") == sha256_bytes(b"hello")

    def test_parse_text_file(self):
        from ingestion.parser import parse_document

        parsed = parse_document("leave.md", b"# Leave\n\nTen days.\n")
        assert parsed.doc_name == "leave"
        assert parsed.extension == ".md"
        assert parsed.doc_id
        assert "Ten days" in parsed.markdown

    def test_parse_text_returns_hash(self):
        from ingestion.parser import parse_text

        markdown, doc_id = parse_text("# Policy\n\nBody", "policy")
        assert markdown.startswith("# Policy")
        assert len(doc_id) == 64

    def test_unsupported_extension_raises(self):
        from ingestion.parser import parse_document

        with pytest.raises(ValueError, match="Unsupported file type"):
            parse_document("malware.exe", b"data")

    def test_empty_document_raises(self):
        from ingestion.parser import parse_document

        with pytest.raises(ValueError, match="No extractable text"):
            parse_document("empty.txt", b"   ")


# ── Qdrant vector store ────────────────────────────────────────


class TestQdrantVectorStore:
    def test_upsert_and_count(self, store):
        chunks = make_chunks(store)

        assert store.count("default") == len(chunks)
        documents = store.list_documents("default")
        assert len(documents) == 1
        assert documents[0]["doc_name"] == "policy"
        assert documents[0]["chunks"] == len(chunks)

    def test_payload_contains_required_metadata(self, store, qdrant_client):
        make_chunks(store, doc_id="doc-42", filename="handbook", workspace="acme")

        point = next(iter(qdrant_client.points.values()))
        payload = point["payload"]
        assert payload["doc_id"] == "doc-42"
        assert payload["filename"] == "handbook"
        assert payload["workspace_id"] == "acme"
        assert "section_path" in payload
        assert "chunk_index" in payload

    def test_deterministic_point_ids_overwrite(self, store):
        first = make_chunks(store, doc_id="same-doc", filename="policy")
        count_after_first = store.count("default")
        make_chunks(store, doc_id="same-doc", filename="policy")

        assert store.count("default") == count_after_first == len(first)

    def test_reindex_new_version_removes_stale_chunks(self, store):
        make_chunks(
            store,
            doc_id="old-version",
            filename="policy",
            text="# Policy\n\n" + "\n\n".join("old paragraph " * 40 for _ in range(4)),
        )
        old_count = store.count("default")
        assert old_count > 1

        make_chunks(
            store,
            doc_id="new-version",
            filename="policy",
            text="# Policy\n\nNew short policy.",
        )

        assert store.count("default") == 1
        assert store.get_document_hash("policy", "default") == "new-version"

    def test_workspace_filtering(self, store):
        make_chunks(store, doc_id="acme-doc", filename="policy", workspace="acme")
        make_chunks(store, doc_id="beta-doc", filename="policy", workspace="beta")

        results = store.hybrid_search(
            "refund",
            [1.0, 0.0, 0.0, 0.0],
            top_k=10,
            workspace_id="acme",
        )

        assert results
        assert all(result.workspace_id == "acme" for result in results)
        assert store.count("acme") == 1
        assert store.count("beta") == 1

    def test_filename_filter(self, store):
        make_chunks(store, doc_id="hr-doc", filename="hr")
        make_chunks(store, doc_id="policy-doc", filename="policy")

        results = store.hybrid_search(
            "refund",
            [1.0, 0.0, 0.0, 0.0],
            top_k=10,
            workspace_id="default",
            doc_filter="policy",
        )

        assert results
        assert all(result.filename == "policy" for result in results)

    def test_delete_document(self, store):
        chunks = make_chunks(store, doc_id="delete-me", filename="temporary")
        assert store.count("default") == len(chunks)

        removed = store.delete_document("temporary", "default")

        assert removed == len(chunks)
        assert store.count("default") == 0

    def test_empty_search(self, store):
        assert store.hybrid_search("q", [1.0, 0.0, 0.0, 0.0]) == []

    def test_hybrid_scores_sorted_and_bounded(self, store):
        make_chunks(store, doc_id="a", filename="a", text="# A\n\nrefund policy details")
        make_chunks(store, doc_id="b", filename="b", text="# B\n\nunrelated shipping information")

        results = store.hybrid_search(
            "refund policy",
            [1.0, 0.0, 0.0, 0.0],
            top_k=5,
            workspace_id="default",
        )
        scores = [result.hybrid_score for result in results]

        assert scores == sorted(scores, reverse=True)
        assert all(0.0 <= score <= 1.0 for score in scores)

    def test_module_level_wrappers(self, active_store):
        from retrieval import vector_store

        chunks = make_chunks(active_store, doc_id="wrapper-doc", filename="wrapped")
        assert vector_store.get_stats("default")["total_chunks"] == len(chunks)
        assert vector_store.list_documents("default")[0]["doc_name"] == "wrapped"
        assert vector_store.get_document_hash("wrapped", "default") == "wrapper-doc"

    def test_feedback_store(self, monkeypatch, tmp_path):
        import retrieval.vector_store as vector_store

        monkeypatch.setattr(vector_store, "DB_PATH", str(tmp_path / "feedback.db"))
        vector_store._init_feedback_tables()
        vector_store.save_feedback("What is the refund policy?", "30 days", "up")
        vector_store.save_feedback("What is the refund policy?", "30 days", "up")
        vector_store.save_feedback("How do I cancel?", "Email us", "down")

        top = vector_store.get_top_questions()
        refund = next(item for item in top if item["question"] == "What is the refund policy?")
        assert refund["count"] == 2
        assert refund["thumbs_up"] == 2


# ── Scoring helpers ────────────────────────────────────────────


class TestScoring:
    def test_cosine_identical(self):
        from retrieval.vector_store import _cosine

        assert abs(_cosine([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) - 1.0) < 1e-6

    def test_cosine_orthogonal(self):
        from retrieval.vector_store import _cosine

        assert abs(_cosine([1, 0, 0], [0, 1, 0])) < 1e-6

    def test_cosine_zero_vector(self):
        from retrieval.vector_store import _cosine

        assert _cosine([1, 2, 3], [0, 0, 0]) == 0.0

    def test_point_id_is_deterministic(self):
        from retrieval.vector_store import make_point_id

        first = make_point_id("doc-1", 3)
        second = make_point_id("doc-1", 3)
        third = make_point_id("doc-1", 4)

        assert first == second
        assert first != third
        assert len(first) == 36


# ── Redis cache ────────────────────────────────────────────────


class TestRAGCache:
    def test_query_embedding_round_trip_and_normalisation(self, rag_cache):
        rag_cache.set_query_embedding("acme", "How do I reset my password?", [0.1, 0.2])

        assert rag_cache.get_query_embedding("acme", "How do I reset my password?") == pytest.approx(
            [0.1, 0.2]
        )
        assert rag_cache.get_query_embedding("acme", "  how   do I reset my PASSWORD?  ") == pytest.approx(
            [0.1, 0.2]
        )
        assert rag_cache.get_query_embedding("other", "How do I reset my password?") is None

    def test_corpus_version_invalidates_embedding(self, rag_cache):
        rag_cache.set_query_embedding("acme", "refund policy", [1.0])
        assert rag_cache.get_query_embedding("acme", "refund policy") is not None

        version = rag_cache.bump_corpus_version("acme")

        assert version == 1
        assert rag_cache.get_query_embedding("acme", "refund policy") is None

    def test_response_cache_and_scope(self, rag_cache):
        response = {"answer": "30 days", "sources": ["policy"], "status": "ok"}
        rag_cache.set_response("acme", "refund?", response)

        assert rag_cache.get_response("acme", "refund?") == response
        assert rag_cache.get_response("acme", "refund?", scope="history") is None

    def test_response_cache_is_invalidated_by_corpus_version(self, rag_cache):
        rag_cache.set_response("acme", "refund?", {"answer": "30 days"})
        rag_cache.bump_corpus_version("acme")

        assert rag_cache.get_response("acme", "refund?") is None

    def test_cache_metrics(self, rag_cache):
        rag_cache.record_hit()
        rag_cache.record_hit()
        rag_cache.record_miss()

        metrics = rag_cache.get_metrics()

        assert metrics == {
            "cache_hits": 2,
            "cache_misses": 1,
            "cache_hit_rate": 0.6667,
        }

    def test_ttls_are_applied(self, rag_cache, fake_redis):
        rag_cache.set_query_embedding("acme", "question", [1.0])
        rag_cache.set_response("acme", "question", {"answer": "ok"})

        assert 86400 in fake_redis.ttls.values()
        assert 3600 in fake_redis.ttls.values()

    def test_fake_redis_ping(self, rag_cache):
        assert rag_cache.ping() is True


# ── Reranker & guardrail ───────────────────────────────────────


class TestReranker:
    def _candidates(self, count=5):
        from retrieval.vector_store import SearchResult

        return [
            SearchResult(
                chunk_id=str(index),
                doc_name="doc",
                content=f"Sentence {index} about the refund policy.",
                semantic_score=index / 10,
                bm25_score=index / 10,
                hybrid_score=index / 10,
            )
            for index in range(count)
        ]

    def test_empty_returns_empty(self):
        from retrieval.reranker import rerank_with_metadata

        outcome = rerank_with_metadata("q", [], top_k=4)
        assert outcome.results == []
        assert outcome.top_score == 0.0

    def test_fallback_respects_top_k(self, monkeypatch):
        import builtins

        import retrieval.reranker as reranker

        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "sentence_transformers":
                raise ImportError
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)
        monkeypatch.setattr(reranker, "_model", None)

        outcome = reranker.rerank_with_metadata("test", self._candidates(10), top_k=4)

        assert len(outcome.results) == 4
        assert outcome.used_cross_encoder is False

    def test_fallback_sorts_by_hybrid_score(self, monkeypatch):
        import builtins

        import retrieval.reranker as reranker

        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "sentence_transformers":
                raise ImportError
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)
        monkeypatch.setattr(reranker, "_model", None)

        outcome = reranker.rerank_with_metadata("test", self._candidates(5), top_k=3)
        scores = [result.hybrid_score for result in outcome.results]

        assert scores == sorted(scores, reverse=True)

    def test_confidence_guardrail(self):
        from retrieval.reranker import is_confident

        assert is_confident(0.5, threshold=0.15) is True
        assert is_confident(0.1, threshold=0.15) is False


# ── Telemetry ──────────────────────────────────────────────────


class TestTelemetry:
    def test_trace_round_trip_and_metrics(self, tmp_path):
        from telemetry import RAGTracer, RAGTrace, aggregate_metrics

        tracer = RAGTracer(str(tmp_path / "traces.jsonl"))
        tracer.log(
            RAGTrace(
                question="refund?",
                workspace_id="acme",
                session_id="s1",
                cache_hit=True,
                embed_ms=0,
                qdrant_ms=0,
                rerank_ms=0,
                llm_ms=0,
                total_ms=2,
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                cost_usd=0.0001,
                status="ok",
            )
        )
        tracer.log(
            RAGTrace(
                question="leave?",
                workspace_id="acme",
                cache_hit=False,
                embed_ms=10,
                qdrant_ms=20,
                rerank_ms=30,
                llm_ms=100,
                total_ms=160,
                prompt_tokens=100,
                completion_tokens=40,
                total_tokens=140,
                cost_usd=0.0004,
                status="ok",
            )
        )

        records = tracer.read_traces()
        summary = aggregate_metrics(records, {"cache_hits": 5, "cache_misses": 5})

        assert len(records) == 2
        assert summary["total_queries"] == 2
        assert summary["cache"]["hit_rate"] == 0.5
        assert summary["latency_ms"]["avg_retrieval_rerank"] == 30.0
        assert summary["tokens"]["total"] == 155
        assert summary["cumulative_cost_usd"] == pytest.approx(0.0005)
        assert summary["status_counts"] == {"ok": 2}

    def test_metrics_without_traces(self):
        from telemetry import aggregate_metrics

        summary = aggregate_metrics([], {"cache_hits": 0, "cache_misses": 0})

        assert summary["total_queries"] == 0
        assert summary["cache"]["hit_rate"] == 0.0
        assert summary["latency_ms"]["within_target"] is True


# ── Generation guardrails ──────────────────────────────────────


class TestGeneration:
    def test_no_chunks_short_circuits(self):
        from retrieval.rag_pipeline import NO_CONTEXT_ANSWER, generate_answer_with_usage

        result = asyncio.run(generate_answer_with_usage("question", []))

        assert result.answer == NO_CONTEXT_ANSWER
        assert result.status == "no_context"
        assert result.total_tokens == 0
        assert result.cost_usd == 0.0


# ── API integration with fakes ─────────────────────────────────


class TestAPI:
    def _client(self, monkeypatch, rag_cache, active_store):
        import api.main as api_main
        from fastapi.testclient import TestClient
        from retrieval.rag_pipeline import GenerationResult
        from telemetry import RAGTracer

        async def fake_embed(texts, batch_size=None):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        async def fake_generate(question, chunks, session_id="default"):
            return GenerationResult(
                answer="Refunds are available for 30 days. Source: policy",
                prompt_tokens=20,
                completion_tokens=10,
                total_tokens=30,
                cost_usd=0.00002,
                provider="groq",
                model="test-model",
                status="ok",
            )

        monkeypatch.setattr(api_main, "cache", rag_cache)
        monkeypatch.setattr(api_main, "embed_texts", fake_embed)
        monkeypatch.setattr(api_main, "generate_answer_with_usage", fake_generate)
        monkeypatch.setattr(
            api_main,
            "tracer",
            RAGTracer(str(active_store.client.__class__.__name__ + "-traces.jsonl")),
        )
        return TestClient(api_main.app)

    def test_health(self, monkeypatch, rag_cache, active_store):
        client = self._client(monkeypatch, rag_cache, active_store)
        with client:
            response = client.get("/health")

        assert response.status_code == 200
        assert response.json()["dependencies"] == {"qdrant": "ok", "redis": "ok"}

    def test_ingest_is_idempotent(self, monkeypatch, rag_cache, active_store):
        client = self._client(monkeypatch, rag_cache, active_store)
        payload = {
            "content": "# Policy\n\n## Refunds\n\nRefunds are available for 30 days.",
            "doc_name": "policy",
        }

        with client:
            first = client.post("/ingest/text", json=payload)
            second = client.post("/ingest/text", json=payload)

        assert first.status_code == 200
        assert first.json()["chunks"] >= 1
        assert second.status_code == 200
        assert second.json()["idempotent"] is True
        assert second.json()["chunks"] == 0

    def test_chat_pipeline_and_metrics(self, monkeypatch, rag_cache, active_store, tmp_path):
        import api.main as api_main
        from telemetry import RAGTracer

        client = self._client(monkeypatch, rag_cache, active_store)
        # Keep trace output inside tmp_path instead of the repository logs folder.
        monkeypatch.setattr(api_main, "tracer", RAGTracer(str(tmp_path / "api-traces.jsonl")))

        with client:
            ingest = client.post(
                "/ingest/text",
                json={
                    "content": "# Policy\n\n## Refunds\n\nRefunds are available for 30 days.",
                    "doc_name": "policy",
                },
            )
            assert ingest.status_code == 200

            chat = client.post("/chat", json={"question": "What is the refund policy?"})
            metrics = client.get("/metrics")

        assert chat.status_code == 200
        assert chat.json()["status"] == "ok"
        assert chat.json()["sources"] == ["policy"]
        assert chat.json()["used_chunks"]
        assert metrics.status_code == 200
        assert metrics.json()["total_queries"] >= 1
        assert metrics.json()["cumulative_cost_usd"] >= 0.0
