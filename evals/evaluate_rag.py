#!/usr/bin/env python
"""Retrieval benchmark for Company Brain.

Measures Recall@20, Precision@4, MRR and p95 latency before and after
cross-encoder reranking against a golden question set.

Usage:
    python evals/evaluate_rag.py --index
    python evals/evaluate_rag.py --dataset evals/golden_dataset.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow `python evals/evaluate_rag.py`
    sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402
from ingestion.chunker import chunk_markdown_document  # noqa: E402
from ingestion.embedder import embed_texts  # noqa: E402
from ingestion.parser import parse_text  # noqa: E402
from retrieval.reranker import rerank_with_metadata  # noqa: E402
from retrieval.vector_store import QdrantVectorStore, SearchResult  # noqa: E402


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return round(ordered[index], 2)


def _is_relevant(result: SearchResult, case: dict) -> bool:
    """Judge relevance using explicit ids, section paths, or keywords."""
    if case.get("relevant_chunk_ids"):
        return result.chunk_id in set(case["relevant_chunk_ids"])

    sections = case.get("relevant_sections") or []
    if sections and result.section_path in sections:
        return True

    keywords = case.get("relevant_keywords") or []
    content = result.content.lower()
    return bool(keywords) and any(keyword.lower() in content for keyword in keywords)


def _precision_at_k(results: list[SearchResult], case: dict, k: int) -> float:
    top = results[:k]
    if not top:
        return 0.0
    relevant = sum(1 for result in top if _is_relevant(result, case))
    return relevant / min(k, len(top))


def _recall_at_k(results: list[SearchResult], case: dict, k: int) -> float:
    expected = int(case.get("num_relevant", 1) or 1)
    relevant = sum(1 for result in results[:k] if _is_relevant(result, case))
    return min(1.0, relevant / expected)


def _reciprocal_rank(results: list[SearchResult], case: dict) -> float:
    for rank, result in enumerate(results, start=1):
        if _is_relevant(result, case):
            return 1.0 / rank
    return 0.0


def index_dataset(store: QdrantVectorStore, dataset: dict, workspace: str) -> int:
    """Index the Markdown documents embedded in the golden dataset."""
    indexed = 0
    for document in dataset.get("documents", []):
        filename = document["filename"]
        markdown = document["markdown"]
        _, doc_id = parse_text(markdown, filename)
        chunks = chunk_markdown_document(
            markdown,
            Path(filename).stem,
            max_chars=settings.MAX_CHARS,
            overlap=settings.CHUNK_OVERLAP,
            doc_id=doc_id,
        )
        embeddings = asyncio.run(embed_texts([chunk.content for chunk in chunks]))
        indexed += store.upsert_chunks(
            chunks,
            embeddings,
            doc_id=doc_id,
            filename=Path(filename).stem,
            workspace_id=workspace,
        )
    return indexed


def evaluate(
    store: QdrantVectorStore,
    dataset: dict,
    workspace: str,
    retrieval_k: int = 20,
    final_k: int = 4,
) -> dict[str, Any]:
    """Run all golden cases and return aggregate metrics."""
    cases = dataset.get("cases", [])
    before_recall, after_recall = [], []
    before_precision, after_precision = [], []
    before_mrr, after_mrr = [], []
    before_latency, after_latency = [], []
    row_details: list[dict] = []

    for case in cases:
        question = case["question"]
        query_embedding = asyncio.run(embed_texts([question]))[0]

        started = time.perf_counter()
        candidates = store.hybrid_search(
            question,
            query_embedding,
            top_k=retrieval_k,
            workspace_id=workspace,
        )
        retrieval_ms = (time.perf_counter() - started) * 1000

        before_recall.append(_recall_at_k(candidates, case, retrieval_k))
        before_precision.append(_precision_at_k(candidates, case, final_k))
        before_mrr.append(_reciprocal_rank(candidates, case))
        before_latency.append(retrieval_ms)

        rerank_started = time.perf_counter()
        outcome = rerank_with_metadata(question, candidates, top_k=final_k)
        rerank_ms = (time.perf_counter() - rerank_started) * 1000
        after_top = outcome.results

        after_recall.append(_recall_at_k(candidates, case, retrieval_k))
        after_precision.append(_precision_at_k(after_top, case, final_k))
        after_mrr.append(_reciprocal_rank(after_top, case))
        after_latency.append(retrieval_ms + rerank_ms)

        row_details.append(
            {
                "question": question,
                "candidates": len(candidates),
                "before_precision": round(before_precision[-1], 4),
                "after_precision": round(after_precision[-1], 4),
                "before_mrr": round(before_mrr[-1], 4),
                "after_mrr": round(after_mrr[-1], 4),
                "retrieval_ms": round(retrieval_ms, 2),
                "rerank_ms": round(rerank_ms, 2),
                "used_cross_encoder": outcome.used_cross_encoder,
            }
        )

    def average(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    return {
        "cases": len(cases),
        "before": {
            "recall_at_k": average(before_recall),
            "precision_at_k": average(before_precision),
            "mrr": average(before_mrr),
            "p95_latency_ms": _percentile(before_latency, 0.95),
        },
        "after": {
            "recall_at_k": average(after_recall),
            "precision_at_k": average(after_precision),
            "mrr": average(after_mrr),
            "p95_latency_ms": _percentile(after_latency, 0.95),
        },
        "retrieval_k": retrieval_k,
        "final_k": final_k,
        "details": row_details,
    }


def render_markdown(results: dict[str, Any], workspace: str) -> str:
    """Render a clean Markdown summary table."""
    before = results["before"]
    after = results["after"]
    retrieval_k = results["retrieval_k"]
    final_k = results["final_k"]

    lines = [
        "# Company Brain Retrieval Benchmark",
        "",
        f"- Workspace: `{workspace}`",
        f"- Cases: **{results['cases']}**",
        f"- Candidate depth: **{retrieval_k}**",
        f"- Final context depth: **{final_k}**",
        "",
        "| Metric | Before rerank | After rerank |",
        "|---|---:|---:|",
        f"| Recall@{retrieval_k} | {before['recall_at_k']:.4f} | {after['recall_at_k']:.4f} |",
        f"| Precision@{final_k} | {before['precision_at_k']:.4f} | {after['precision_at_k']:.4f} |",
        f"| MRR | {before['mrr']:.4f} | {after['mrr']:.4f} |",
        f"| p95 latency (ms) | {before['p95_latency_ms']:.2f} | {after['p95_latency_ms']:.2f} |",
        "",
        "## Per-question details",
        "",
        "| Question | Candidates | P@4 before | P@4 after | MRR before | MRR after | Retrieval ms | Rerank ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results["details"]:
        question = row["question"].replace("|", "\\|")
        lines.append(
            f"| {question} | {row['candidates']} | {row['before_precision']:.4f} | "
            f"{row['after_precision']:.4f} | {row['before_mrr']:.4f} | "
            f"{row['after_mrr']:.4f} | {row['retrieval_ms']:.2f} | {row['rerank_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "> Latency includes query embedding and Qdrant retrieval; the *after* column",
            "> additionally includes cross-encoder reranking.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default=str(ROOT / "evals" / "golden_dataset.json"),
        help="Path to the golden dataset JSON",
    )
    parser.add_argument("--workspace", default=settings.WORKSPACE_ID)
    parser.add_argument("--collection", default=settings.QDRANT_COLLECTION)
    parser.add_argument("--retrieval-k", type=int, default=20)
    parser.add_argument("--final-k", type=int, default=4)
    parser.add_argument(
        "--index",
        action="store_true",
        help="Index the dataset's documents before evaluating",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "evals" / "results.md"),
        help="Write the Markdown summary here",
    )
    args = parser.parse_args(argv)

    dataset_path = Path(args.dataset)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    store = QdrantVectorStore(collection=args.collection)
    store.ensure_collection()

    if args.index or store.count(args.workspace) == 0:
        indexed = index_dataset(store, dataset, args.workspace)
        print(f"Indexed {indexed} chunks into '{args.collection}' ({args.workspace}).")

    results = evaluate(
        store,
        dataset,
        args.workspace,
        retrieval_k=args.retrieval_k,
        final_k=args.final_k,
    )
    markdown = render_markdown(results, args.workspace)
    print(markdown)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(markdown + "\n", encoding="utf-8")
        print(f"\nWrote summary to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
