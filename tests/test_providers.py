"""Provider adapters tested against mocked HTTP and Qdrant's in-memory engine (no network, no keys)."""
import asyncio
import json

import httpx
import pytest
from qdrant_client import AsyncQdrantClient

from app.config import Settings
from app.interfaces import Point, UpstreamError
from app.pipeline import RagService, doc_id_for, point_id_for
from app.providers import CohereEmbedder, CohereReranker, GroqLLM, post_json
from app.vectorstore import QdrantStore
from tests.fakes import HashEmbedder, KeywordReranker, ScriptedLLM


def run(coro):
    return asyncio.run(coro)


def client_with(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_cohere_embed_batches_and_sends_input_type():
    calls = []

    def handler(req: httpx.Request):
        body = json.loads(req.content)
        calls.append(body)
        assert req.headers["authorization"] == "Bearer k"
        return httpx.Response(200, json={"embeddings": {"float": [[0.1, 0.2]] * len(body["texts"])}, "meta": {"billed_units": {"input_tokens": 7}}})

    async def go():
        async with client_with(handler) as c:
            return await CohereEmbedder(c, "k", "embed-english-v3.0").embed_documents([f"t{i}" for i in range(100)])

    res = run(go())
    assert [len(c["texts"]) for c in calls] == [96, 4]
    assert all(c["input_type"] == "search_document" and c["embedding_types"] == ["float"] for c in calls)
    assert len(res.vectors) == 100 and res.tokens == 14


def test_cohere_rerank_parses_results():
    def handler(req):
        body = json.loads(req.content)
        assert body["top_n"] == 2 and body["query"] == "q"
        return httpx.Response(200, json={"results": [{"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]})

    async def go():
        async with client_with(handler) as c:
            return await CohereReranker(c, "k", "rerank-v3.5").rerank("q", ["a", "b", "c"], 2)

    assert run(go()) == [(2, 0.9), (0, 0.2)]


def test_groq_parses_text_and_usage():
    def handler(req):
        body = json.loads(req.content)
        assert body["messages"][0]["role"] == "system"
        return httpx.Response(200, json={"choices": [{"message": {"content": " Hi [1] "}}], "usage": {"prompt_tokens": 50, "completion_tokens": 3}})

    async def go():
        async with client_with(handler) as c:
            return await GroqLLM(c, "k", "m").complete("sys", "user")

    r = run(go())
    assert (r.text, r.prompt_tokens, r.completion_tokens) == ("Hi [1]", 50, 3)


def test_retries_on_429_then_succeeds_and_gives_up_on_400():
    state = {"n": 0}

    def flaky(req):
        state["n"] += 1
        if state["n"] < 3:
            return httpx.Response(429, json={"message": "slow down"}, headers={"retry-after": "0"})
        return httpx.Response(200, json={"ok": True})

    def bad(req):
        return httpx.Response(401, json={"message": "invalid api token"})

    async def go():
        async with client_with(flaky) as c:
            ok = await post_json(c, "x", "https://x.test", {}, {}, base_delay=0)
        async with client_with(bad) as c:
            with pytest.raises(UpstreamError) as e:
                await post_json(c, "x", "https://x.test", {}, {}, base_delay=0)
        return ok, e.value

    ok, err = run(go())
    assert ok == {"ok": True} and state["n"] == 3
    assert err.status == 401 and "invalid api token" in err.detail


def test_retries_exhausted_raises_upstream_error():
    async def go():
        async with client_with(lambda r: httpx.Response(503, json={"message": "down"})) as c:
            await post_json(c, "x", "https://x.test", {}, {}, retries=2, base_delay=0)

    with pytest.raises(UpstreamError):
        run(go())


# ---- Qdrant adapter against the real client library running in-memory ----------------------------

def make_store(dim=4):
    return QdrantStore("", "", "test_col", dim, client=AsyncQdrantClient(location=":memory:"))


def test_qdrant_store_roundtrip():
    async def go():
        store = make_store()
        await store.ensure_ready()
        await store.ensure_ready()  # idempotent
        doc = doc_id_for("a.md")

        def pt(pos, vec, source="a.md", d=doc):
            return Point(point_id_for(d, pos), vec, {"doc_id": d, "source": source, "title": "T", "section": "S", "position": pos, "text": f"chunk {pos}"})

        await store.upsert([pt(0, [1, 0, 0, 0]), pt(1, [0, 1, 0, 0]), pt(2, [0, 0, 1, 0])])
        await store.upsert([pt(0, [1, 0, 0, 0])])  # same id -> overwrite, no duplicate
        other = doc_id_for("b.md")
        await store.upsert([pt(0, [0, 0, 0, 1], "b.md", other)])
        assert [d["chunks"] for d in await store.list_docs()] == [3, 1]

        hits = await store.search([1, 0, 0, 0], 5)
        assert hits[0].payload["text"] == "chunk 0" and len(hits[0].vector) == 4 and len(hits) == 4
        only_b = await store.search([1, 0, 0, 0], 5, source="b.md")
        assert [h.payload["source"] for h in only_b] == ["b.md"]

        await store.delete_stale(doc, 1)  # doc shrank to 1 chunk
        assert [d["chunks"] for d in await store.list_docs()] == [1, 1]
        await store.delete_doc(doc)
        assert [d["source"] for d in await store.list_docs()] == ["b.md"]

    run(go())


def test_qdrant_dimension_mismatch_is_reported():
    async def go():
        client = AsyncQdrantClient(location=":memory:")
        await QdrantStore("", "", "col", 4, client=client).ensure_ready()
        with pytest.raises(UpstreamError, match="EMBED_DIM"):
            await QdrantStore("", "", "col", 8, client=client).ensure_ready()

    run(go())


def test_full_pipeline_on_real_qdrant_client():
    """Ingest + query through the real Qdrant client API (fake embedder/reranker/LLM)."""
    from pathlib import Path

    from tests import fakes

    async def go():
        store = make_store(fakes.DIM)
        await store.ensure_ready()
        svc = RagService(Settings(relevance_threshold=0.3), HashEmbedder(), KeywordReranker(), ScriptedLLM(), store)
        data = Path(__file__).resolve().parent.parent / "data"
        for f in sorted(data.glob("*.md")):
            await svc.ingest(f.read_text(encoding="utf-8"), f.name)
        r = await svc.query("When does the weekly on-call handoff happen?")
        return r

    r = run(go())
    assert not r.no_answer and any("every Monday at 10:00 UTC" in s.text for s in r.sources)
