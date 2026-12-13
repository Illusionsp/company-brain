"""Retrieval-augmented generation orchestration.

The LLM is only called after retrieval and reranking succeed.  Provider
responses carry token usage so the API can estimate USD cost per query.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from typing import List

import httpx

from config import settings
from retrieval.vector_store import SearchResult

logger = logging.getLogger(__name__)
_sessions: dict[str, list] = {}

NO_CONTEXT_ANSWER = "I don't know based on the uploaded documents."

# Approximate public list prices in USD per 1M tokens (input, output).
# Update these as provider pricing changes; they are only used for telemetry.
_TOKEN_COSTS_PER_1M: dict[str, tuple[float, float]] = {
    "groq": (0.59, 0.79),
    "gemini": (0.075, 0.30),
    "anthropic": (3.00, 15.00),
    "openai": (0.15, 0.60),
    "none": (0.0, 0.0),
}

SYSTEM_PROMPT = """You are Company Brain — an internal AI assistant.
You answer questions ONLY from the provided document excerpts.

Strict rules:
1. Use ONLY information from the provided context. Never use outside knowledge.
2. If the answer is NOT clearly in the context, respond EXACTLY with:
   "I don't know based on the uploaded documents."
3. Never guess, assume, or make up information. Accuracy matters more than completeness.
4. Keep answers concise — 2-4 sentences for most questions.
5. Always end your answer with: "Source: [document name(s) used]"
6. For off-topic questions: "I can only answer questions about the uploaded documents."

Remember: saying "I don't know" when you don't know is better than a confident wrong answer."""


@dataclass
class GenerationResult:
    """Answer text plus token accounting and status."""

    answer: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    model: str = ""
    provider: str = ""
    status: str = "ok"


def estimate_tokens(text: str) -> int:
    """Rough token estimate used only when a provider omits usage data."""
    return max(1, len(text) // 4)


def estimate_cost(provider: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost from the configured provider price table."""
    input_price, output_price = _TOKEN_COSTS_PER_1M.get(provider, (0.0, 0.0))
    return round(
        (prompt_tokens / 1_000_000) * input_price
        + (completion_tokens / 1_000_000) * output_price,
        8,
    )


def _result(
    answer: str,
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    status: str = "ok",
) -> GenerationResult:
    prompt_tokens = max(0, int(prompt_tokens or 0))
    completion_tokens = max(0, int(completion_tokens or 0))
    return GenerationResult(
        answer=answer,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        cost_usd=estimate_cost(provider, prompt_tokens, completion_tokens),
        model=model,
        provider=provider,
        status=status,
    )


async def generate_answer_with_usage(
    question: str,
    chunks: List[SearchResult],
    session_id: str = "default",
) -> GenerationResult:
    """Generate a grounded answer and return token/cost metadata."""
    if not chunks:
        return _result(NO_CONTEXT_ANSWER, "none", "", 0, 0, status="no_context")

    context = "\n\n---\n\n".join(
        f"[Source: {chunk.filename or chunk.doc_name}"
        f"{' > ' + chunk.section_path if chunk.section_path else ''}]\n{chunk.content}"
        for chunk in chunks
    )

    history = _sessions.get(session_id, [])
    messages = [
        {"role": message["role"], "content": message["content"]}
        for message in history[-12:]
    ]
    messages.append(
        {
            "role": "user",
            "content": f"Context from documents:\n\n{context}\n\n---\n\nQuestion: {question}",
        }
    )

    provider = settings.ai_provider()
    if provider == "none":
        answer = (
            "⚠️ No AI key configured.\n\n"
            "Add one of these to your .env:\n"
            "• GROQ_API_KEY (free) — console.groq.com\n"
            "• GEMINI_API_KEY (free) — ai.google.dev"
        )
        return _result(answer, "none", "", 0, 0, status="error")

    try:
        if provider == "groq":
            answer, prompt_tokens, completion_tokens, model = await _groq(messages)
        elif provider == "gemini":
            answer, prompt_tokens, completion_tokens, model = await _gemini(
                question, context
            )
        elif provider == "anthropic":
            answer, prompt_tokens, completion_tokens, model = await _anthropic(messages)
        else:
            answer, prompt_tokens, completion_tokens, model = await _openai(messages)
    except httpx.HTTPStatusError as exc:
        logger.error("AI %s error %s", provider, exc.response.status_code)
        return _result(
            f"AI error ({exc.response.status_code}). Check your API key.",
            provider,
            "",
            0,
            0,
            status="error",
        )
    except Exception as exc:
        logger.error("Generation failed: %s", exc)
        return _result(
            "Something went wrong. Please try again.",
            provider,
            "",
            0,
            0,
            status="error",
        )

    if not prompt_tokens:
        prompt_tokens = estimate_tokens(SYSTEM_PROMPT + context + question)
    if not completion_tokens:
        completion_tokens = estimate_tokens(answer)

    _sessions.setdefault(session_id, [])
    _sessions[session_id] += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]

    return _result(answer, provider, model, prompt_tokens, completion_tokens)


async def generate_answer(
    question: str,
    chunks: List[SearchResult],
    session_id: str = "default",
) -> str:
    """Backwards-compatible string-returning generation helper."""
    result = await generate_answer_with_usage(question, chunks, session_id)
    return result.answer


async def _groq(messages: list[dict]) -> tuple[str, int, int, str]:
    model = "llama-3.3-70b-versatile"
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"},
            json={
                "model": model,
                "max_tokens": settings.MAX_TOKENS,
                "temperature": settings.TEMPERATURE,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
            },
        )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage", {})
        return (
            body["choices"][0]["message"]["content"],
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
            model,
        )


async def _gemini(question: str, context: str) -> tuple[str, int, int, str]:
    model = "gemini-1.5-flash"
    prompt = f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\nQuestion: {question}"
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={settings.GEMINI_API_KEY}",
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": settings.TEMPERATURE,
                    "maxOutputTokens": settings.MAX_TOKENS,
                },
            },
        )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usageMetadata", {})
        return (
            body["candidates"][0]["content"]["parts"][0]["text"],
            int(usage.get("promptTokenCount", 0)),
            int(usage.get("candidatesTokenCount", 0)),
            model,
        )


async def _anthropic(messages: list[dict]) -> tuple[str, int, int, str]:
    model = "claude-sonnet-4-6"
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": settings.ANTHROPIC_API_KEY,
                "anthropic-version": "2023-06-01",
            },
            json={
                "model": model,
                "max_tokens": settings.MAX_TOKENS,
                "system": SYSTEM_PROMPT,
                "messages": messages,
            },
        )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage", {})
        return (
            body["content"][0]["text"],
            int(usage.get("input_tokens", 0)),
            int(usage.get("output_tokens", 0)),
            model,
        )


async def _openai(messages: list[dict]) -> tuple[str, int, int, str]:
    model = "gpt-4o-mini"
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.OPENAI_API_KEY}"},
            json={
                "model": model,
                "max_tokens": settings.MAX_TOKENS,
                "temperature": settings.TEMPERATURE,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
            },
        )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage", {})
        return (
            body["choices"][0]["message"]["content"],
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
            model,
        )


def clear_session(session_id: str) -> None:
    _sessions.pop(session_id, None)


def session_turns(session_id: str) -> int:
    return len(_sessions.get(session_id, [])) // 2


def session_signature(session_id: str) -> str:
    """Short hash of recent conversation history for cache scoping."""
    history = _sessions.get(session_id, [])
    material = json.dumps(history[-6:], sort_keys=True, default=str)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]
