"""Offline fakes for every external provider, so the full pipeline runs in tests."""
from __future__ import annotations

import hashlib
import math
import re

from app.chunking import estimate_tokens
from app.interfaces import EmbedResult, Hit, LLMResult, Point

DIM = 256
_WORD = re.compile(r"[a-z0-9$]+")


def _vec(text: str) -> list[float]:
    v = [0.0] * DIM
    for w in _WORD.findall(text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class HashEmbedder:
    async def embed_documents(self, texts):
        return EmbedResult([_vec(t) for t in texts], sum(estimate_tokens(t) for t in texts))

    async def embed_query(self, text):
        return EmbedResult([_vec(text)], estimate_tokens(text))


class KeywordReranker:
    """Score = share of the query's content words present in the document."""

    async def rerank(self, query, documents, top_n):
        words = {w for w in _WORD.findall(query.lower()) if len(w) > 3}
        scored = []
        for i, d in enumerate(documents):
            dw = set(_WORD.findall(d.lower()))
            scored.append((i, len(words & dw) / max(len(words), 1)))
        return sorted(scored, key=lambda x: -x[1])[:top_n]


class ScriptedLLM:
    def __init__(self, reply: str | None = None):
        self.reply = reply
        self.last_user = ""

    async def complete(self, system, user):
        self.last_user = user
        if self.reply is not None:
            text = self.reply
        elif "parental" in user.lower():
            text = "NO_ANSWER"
        else:
            text = "Per the documents the answer is stated [1]."
        return LLMResult(text, estimate_tokens(system + user), estimate_tokens(text))


class MemoryStore:
    def __init__(self):
        self.points: dict[str, Point] = {}
        self.ready = False

    async def ensure_ready(self):
        self.ready = True

    async def upsert(self, points):
        for p in points:
            self.points[p.id] = p

    async def delete_stale(self, doc_id, keep_below_position):
        for pid in [k for k, p in self.points.items() if p.payload["doc_id"] == doc_id and p.payload["position"] >= keep_below_position]:
            del self.points[pid]

    async def delete_doc(self, doc_id):
        for pid in [k for k, p in self.points.items() if p.payload["doc_id"] == doc_id]:
            del self.points[pid]

    async def search(self, vector, limit, source=None):
        pts = [p for p in self.points.values() if not source or p.payload["source"] == source]
        hits = [Hit(p.id, sum(a * b for a, b in zip(vector, p.vector)), p.vector, p.payload) for p in pts]
        return sorted(hits, key=lambda h: -h.score)[:limit]

    async def list_docs(self):
        docs = {}
        for p in self.points.values():
            d = docs.setdefault(p.payload["doc_id"], {"doc_id": p.payload["doc_id"], "source": p.payload["source"], "title": p.payload["title"], "chunks": 0})
            d["chunks"] += 1
        return sorted(docs.values(), key=lambda d: d["source"])

    async def close(self):
        pass
