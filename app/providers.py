"""HTTP clients for Cohere (embeddings + rerank) and Groq (LLM).

Plain httpx on purpose: three small REST calls, easy to read, easy to retry.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from .chunking import estimate_tokens
from .interfaces import EmbedResult, LLMResult, UpstreamError

log = logging.getLogger("rag.providers")

COHERE_BASE = "https://api.cohere.com/v2"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
_RETRY_STATUS = {429, 500, 502, 503, 504}
EMBED_BATCH = 96  # Cohere's per-call limit


async def post_json(
    client: httpx.AsyncClient,
    provider: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    retries: int = 3,
    base_delay: float = 1.0,
) -> dict[str, Any]:
    """POST JSON with exponential backoff on 429/5xx/network errors."""
    delay = base_delay
    last = "unknown error"
    for attempt in range(retries + 1):
        retry_after: float | None = None
        try:
            resp = await client.post(url, headers=headers, json=payload)
        except httpx.TransportError as exc:
            last = f"network error ({type(exc).__name__})"
            status = None
        else:
            if resp.status_code < 400:
                return resp.json()
            status = resp.status_code
            last = _error_message(resp)
            if status not in _RETRY_STATUS:
                raise UpstreamError(provider, last, status)
            try:
                retry_after = float(resp.headers.get("retry-after", ""))
            except ValueError:
                retry_after = None
        if attempt == retries:
            raise UpstreamError(provider, last, status)
        wait = min(retry_after if retry_after is not None else delay, 20.0)
        log.warning("%s call failed (%s); retry %d/%d in %.1fs", provider, last, attempt + 1, retries, wait)
        await asyncio.sleep(wait)
        delay *= 2
    raise UpstreamError(provider, last)  # pragma: no cover


def _error_message(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        msg = body.get("message") or body.get("error", {}).get("message") or body
    except ValueError:
        msg = resp.text[:200]
    return f"HTTP {resp.status_code}: {str(msg)[:300]}"


class CohereEmbedder:
    def __init__(self, client: httpx.AsyncClient, api_key: str, model: str):
        self.client, self.model = client, model
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    async def _embed(self, texts: list[str], input_type: str) -> EmbedResult:
        vectors: list[list[float]] = []
        tokens = 0
        for i in range(0, len(texts), EMBED_BATCH):
            batch = texts[i : i + EMBED_BATCH]
            data = await post_json(
                self.client,
                "cohere-embed",
                f"{COHERE_BASE}/embed",
                self.headers,
                {
                    "model": self.model,
                    "texts": batch,
                    "input_type": input_type,
                    "embedding_types": ["float"],
                },
            )
            vectors.extend(data["embeddings"]["float"])
            billed = (data.get("meta") or {}).get("billed_units") or {}
            tokens += int(billed.get("input_tokens") or sum(estimate_tokens(t) for t in batch))
        return EmbedResult(vectors=vectors, tokens=tokens)

    async def embed_documents(self, texts: list[str]) -> EmbedResult:
        return await self._embed(texts, "search_document")

    async def embed_query(self, text: str) -> EmbedResult:
        return await self._embed([text], "search_query")


class CohereReranker:
    def __init__(self, client: httpx.AsyncClient, api_key: str, model: str):
        self.client, self.model = client, model
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    async def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        data = await post_json(
            self.client,
            "cohere-rerank",
            f"{COHERE_BASE}/rerank",
            self.headers,
            {"model": self.model, "query": query, "documents": documents, "top_n": min(top_n, len(documents))},
        )
        return [(int(r["index"]), float(r["relevance_score"])) for r in data["results"]]


class GroqLLM:
    def __init__(self, client: httpx.AsyncClient, api_key: str, model: str):
        self.client, self.model = client, model
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    async def complete(self, system: str, user: str) -> LLMResult:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.1,
            # Reasoning models spend part of this budget "thinking" before the visible answer.
            "max_tokens": 1500,
        }
        if self.model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"  # fast, cheap, plenty for grounded Q&A
        data = await post_json(self.client, "groq", GROQ_URL, self.headers, payload)
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError) as exc:
            raise UpstreamError("groq", "unexpected response shape") from exc
        if not text.strip():
            why = "ran out of tokens while reasoning" if choice.get("finish_reason") == "length" else "returned an empty answer"
            raise UpstreamError("groq", f"model {why}; try again or raise max_tokens")
        usage = data.get("usage") or {}
        return LLMResult(
            text=text.strip(),
            prompt_tokens=int(usage.get("prompt_tokens") or estimate_tokens(system + user)),
            completion_tokens=int(usage.get("completion_tokens") or estimate_tokens(text)),
        )
