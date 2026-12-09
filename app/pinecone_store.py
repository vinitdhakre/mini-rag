"""Pinecone (serverless) vector store.

Index config (also documented in the README):
  index      : PINECONE_INDEX (default ``mini-rag``), created on first start if absent
  spec       : serverless, PINECONE_CLOUD / PINECONE_REGION (free plan: aws / us-east-1)
  vector     : dimension = EMBED_DIM (1024 for Cohere embed-english-v3.0), cosine metric
  vector id  : "<doc_id>#<position>"  -> deterministic, so re-indexing a document overwrites
               its vectors; the prefix lets us list / delete one document's chunks
  metadata   : doc_id, source, title, section, sections, position, total_chunks,
               char_start, char_end, token_estimate, text
  namespace  : default

Serverless indexes cannot delete by metadata filter, so deletes go through
``list(prefix=...)`` -> ``delete(ids=...)``.  The Pinecone SDK is synchronous, so every
call runs in a worker thread to keep the event loop free.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from pinecone import Pinecone, ServerlessSpec

from .interfaces import Hit, Point, UpstreamError

log = logging.getLogger("rag.pinecone")


def _wrap(exc: Exception) -> UpstreamError:
    return UpstreamError("pinecone", f"{type(exc).__name__}: {str(exc)[:300]}")


def _page_ids(page: Any) -> list[str]:
    """list() yields ListResponse pages in new SDKs and plain id lists in older ones."""
    items = getattr(page, "vectors", page)
    return [getattr(i, "id", i) for i in items]


class PineconeStore:
    def __init__(
        self,
        api_key: str,
        index_name: str,
        dim: int,
        cloud: str = "aws",
        region: str = "us-east-1",
        pc: Any = None,
        index: Any = None,
    ):
        self.index_name, self.dim, self.cloud, self.region = index_name, dim, cloud, region
        self.pc = pc or Pinecone(api_key=api_key)
        self.index = index

    # ---------------------------------------------------------------- setup
    def _ensure_ready(self) -> None:
        if self.index is not None:
            return
        if not self.pc.has_index(self.index_name):
            log.info("creating Pinecone index %s (dim=%d, cosine, %s/%s)", self.index_name, self.dim, self.cloud, self.region)
            self.pc.create_index(
                name=self.index_name,
                dimension=self.dim,
                metric="cosine",
                spec=ServerlessSpec(cloud=self.cloud, region=self.region),
            )  # waits until the index is ready
        desc = self.pc.describe_index(self.index_name)
        if getattr(desc, "dimension", self.dim) != self.dim:
            raise UpstreamError(
                "pinecone",
                f"index '{self.index_name}' has dimension {desc.dimension} but EMBED_DIM={self.dim}; "
                "use a new PINECONE_INDEX or fix EMBED_DIM",
            )
        self.index = self.pc.Index(host=desc.host)

    async def ensure_ready(self) -> None:
        try:
            await asyncio.to_thread(self._ensure_ready)
        except UpstreamError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise _wrap(exc) from exc

    # ---------------------------------------------------------------- writes
    @staticmethod
    def _vid(payload: dict[str, Any]) -> str:
        return f"{payload['doc_id']}#{payload['position']}"

    def _upsert(self, points: list[Point]) -> None:
        for i in range(0, len(points), 100):
            batch = points[i : i + 100]
            self.index.upsert(
                vectors=[{"id": self._vid(p.payload), "values": p.vector, "metadata": p.payload} for p in batch]
            )

    async def upsert(self, points: list[Point]) -> None:
        try:
            await asyncio.to_thread(self._upsert, points)
        except Exception as exc:  # noqa: BLE001
            raise _wrap(exc) from exc

    def _doc_ids(self, doc_id: str) -> list[str]:
        ids: list[str] = []
        for page in self.index.list(prefix=f"{doc_id}#"):
            ids.extend(_page_ids(page))
        return ids

    def _delete_ids(self, ids: list[str]) -> None:
        for i in range(0, len(ids), 500):
            self.index.delete(ids=ids[i : i + 500])

    def _delete_stale(self, doc_id: str, keep_below_position: int) -> None:
        stale = [i for i in self._doc_ids(doc_id) if int(i.rsplit("#", 1)[1]) >= keep_below_position]
        if stale:
            self._delete_ids(stale)

    async def delete_stale(self, doc_id: str, keep_below_position: int) -> None:
        try:
            await asyncio.to_thread(self._delete_stale, doc_id, keep_below_position)
        except Exception as exc:  # noqa: BLE001
            raise _wrap(exc) from exc

    def _delete_doc(self, doc_id: str) -> None:
        ids = self._doc_ids(doc_id)
        if ids:
            self._delete_ids(ids)

    async def delete_doc(self, doc_id: str) -> None:
        try:
            await asyncio.to_thread(self._delete_doc, doc_id)
        except Exception as exc:  # noqa: BLE001
            raise _wrap(exc) from exc

    # ----------------------------------------------------------------- reads
    def _search(self, vector: list[float], limit: int, source: str | None) -> list[Hit]:
        kwargs: dict[str, Any] = {"vector": vector, "top_k": limit, "include_metadata": True, "include_values": True}
        if source:
            kwargs["filter"] = {"source": {"$eq": source}}
        res = self.index.query(**kwargs)
        return [
            Hit(id=m.id, score=float(m.score), vector=list(m.values or []), payload=dict(m.metadata or {}))
            for m in res.matches
        ]

    async def search(self, vector: list[float], limit: int, source: str | None = None) -> list[Hit]:
        try:
            return await asyncio.to_thread(self._search, vector, limit, source)
        except Exception as exc:  # noqa: BLE001
            raise _wrap(exc) from exc

    def _list_docs(self) -> list[dict[str, Any]]:
        counts: dict[str, int] = {}
        first_id: dict[str, str] = {}
        for page in self.index.list():
            for vid in _page_ids(page):
                doc = vid.rsplit("#", 1)[0]
                counts[doc] = counts.get(doc, 0) + 1
                first_id.setdefault(doc, vid)
        docs = []
        for doc, n in counts.items():
            meta: dict[str, Any] = {}
            res = self.index.fetch(ids=[f"{doc}#0"])
            vecs = getattr(res, "vectors", {}) or {}
            if not vecs:  # chunk 0 not visible yet (eventual consistency) -> fall back to any chunk
                vecs = getattr(self.index.fetch(ids=[first_id[doc]]), "vectors", {}) or {}
            if vecs:
                meta = dict(next(iter(vecs.values())).metadata or {})
            docs.append({"doc_id": doc, "source": meta.get("source", doc), "title": meta.get("title", ""), "chunks": n})
        return sorted(docs, key=lambda d: str(d["source"]))

    async def list_docs(self) -> list[dict[str, Any]]:
        try:
            return await asyncio.to_thread(self._list_docs)
        except Exception as exc:  # noqa: BLE001
            raise _wrap(exc) from exc

    async def close(self) -> None:
        close = getattr(self.pc, "close", None)
        if callable(close):
            try:
                await asyncio.to_thread(close)
            except Exception:  # noqa: BLE001
                pass
