"""Qdrant Cloud vector store.

Index config (also documented in the README):
  collection : QDRANT_COLLECTION (default ``mini_rag_chunks``)
  vector     : size = EMBED_DIM (1024 for Cohere embed-english-v3.0), cosine distance
  payload    : doc_id, source, title, section, sections, position, total_chunks,
               char_start, char_end, token_estimate, text
  indexes    : keyword(doc_id), keyword(source), integer(position)
  point id   : uuid5(doc_id + ":" + position)  -> deterministic, so re-indexing
               the same document overwrites its points instead of duplicating them
"""
from __future__ import annotations

import logging
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from .interfaces import Hit, Point, UpstreamError

log = logging.getLogger("rag.qdrant")


def _wrap(exc: Exception) -> UpstreamError:
    return UpstreamError("qdrant", f"{type(exc).__name__}: {str(exc)[:300]}")


class QdrantStore:
    def __init__(self, url: str, api_key: str, collection: str, dim: int, client: AsyncQdrantClient | None = None):
        self.collection, self.dim = collection, dim
        self.client = client or AsyncQdrantClient(url=url, api_key=api_key, timeout=30)

    async def ensure_ready(self) -> None:
        try:
            if not await self.client.collection_exists(self.collection):
                log.info("creating collection %s (dim=%d, cosine)", self.collection, self.dim)
                await self.client.create_collection(
                    collection_name=self.collection,
                    vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
                )
            else:
                info = await self.client.get_collection(self.collection)
                params = info.config.params.vectors
                size = getattr(params, "size", None)
                if size is not None and size != self.dim:
                    raise UpstreamError(
                        "qdrant",
                        f"collection '{self.collection}' has dim {size} but EMBED_DIM={self.dim}; "
                        "use a new QDRANT_COLLECTION or fix EMBED_DIM",
                    )
            for field, schema in (
                ("doc_id", models.PayloadSchemaType.KEYWORD),
                ("source", models.PayloadSchemaType.KEYWORD),
                ("position", models.PayloadSchemaType.INTEGER),
            ):
                await self.client.create_payload_index(self.collection, field_name=field, field_schema=schema)
        except UpstreamError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise _wrap(exc) from exc

    async def upsert(self, points: list[Point]) -> None:
        try:
            for i in range(0, len(points), 64):
                batch = points[i : i + 64]
                await self.client.upsert(
                    self.collection,
                    points=[models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in batch],
                    wait=True,
                )
        except Exception as exc:  # noqa: BLE001
            raise _wrap(exc) from exc

    async def delete_stale(self, doc_id: str, keep_below_position: int) -> None:
        """Remove leftover chunks when a re-indexed document got shorter."""
        try:
            await self.client.delete(
                self.collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
                            models.FieldCondition(key="position", range=models.Range(gte=keep_below_position)),
                        ]
                    )
                ),
                wait=True,
            )
        except Exception as exc:  # noqa: BLE001
            raise _wrap(exc) from exc

    async def delete_doc(self, doc_id: str) -> None:
        try:
            await self.client.delete(
                self.collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
                    )
                ),
                wait=True,
            )
        except Exception as exc:  # noqa: BLE001
            raise _wrap(exc) from exc

    async def search(self, vector: list[float], limit: int, source: str | None = None) -> list[Hit]:
        flt = None
        if source:
            flt = models.Filter(must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))])
        try:
            res = await self.client.query_points(
                self.collection,
                query=vector,
                limit=limit,
                query_filter=flt,
                with_payload=True,
                with_vectors=True,
            )
        except Exception as exc:  # noqa: BLE001
            raise _wrap(exc) from exc
        return [Hit(id=str(p.id), score=float(p.score), vector=list(p.vector), payload=dict(p.payload or {})) for p in res.points]

    async def list_docs(self) -> list[dict[str, Any]]:
        docs: dict[str, dict[str, Any]] = {}
        offset = None
        try:
            while True:
                points, offset = await self.client.scroll(
                    self.collection,
                    limit=256,
                    offset=offset,
                    with_payload=["doc_id", "source", "title"],
                    with_vectors=False,
                )
                for p in points:
                    pl = p.payload or {}
                    d = docs.setdefault(
                        pl.get("doc_id", "?"),
                        {"doc_id": pl.get("doc_id"), "source": pl.get("source"), "title": pl.get("title"), "chunks": 0},
                    )
                    d["chunks"] += 1
                if offset is None:
                    break
        except Exception as exc:  # noqa: BLE001
            raise _wrap(exc) from exc
        return sorted(docs.values(), key=lambda d: str(d["source"]))

    async def close(self) -> None:
        await self.client.close()
