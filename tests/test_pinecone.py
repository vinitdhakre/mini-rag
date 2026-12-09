"""PineconeStore against a faithful in-memory fake of the Pinecone SDK surface it uses."""
import asyncio
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from app.config import Settings
from app.interfaces import Point, UpstreamError
from app.pinecone_store import PineconeStore
from app.pipeline import RagService, doc_id_for, point_id_for
from tests import fakes


class FakeIndex:
    def __init__(self, new_style=True):
        self.data, self.new_style = {}, new_style
        self.query_kwargs = None

    def upsert(self, vectors):
        for v in vectors:
            self.data[v["id"]] = v

    def query(self, **kw):
        self.query_kwargs = kw
        flt = kw.get("filter")
        rows = [v for v in self.data.values() if not flt or v["metadata"]["source"] == flt["source"]["$eq"]]
        scored = [(sum(a * b for a, b in zip(kw["vector"], v["values"])), v) for v in rows]
        scored.sort(key=lambda t: -t[0])
        return NS(matches=[NS(id=v["id"], score=s, values=v["values"], metadata=v["metadata"]) for s, v in scored[: kw["top_k"]]])

    def list(self, prefix=None, **_):
        ids = sorted(i for i in self.data if i.startswith(prefix or ""))
        for k in range(0, len(ids), 2):  # small pages to exercise pagination
            page = ids[k : k + 2]
            yield NS(vectors=[NS(id=i) for i in page]) if self.new_style else page

    def delete(self, ids):
        for i in ids:
            self.data.pop(i, None)

    def fetch(self, ids):
        return NS(vectors={i: NS(metadata=self.data[i]["metadata"]) for i in ids if i in self.data})


class FakePC:
    def __init__(self, dim=1024, existing=False, new_style=True):
        self.indexes = {"mini-rag": dim} if existing else {}
        self.idx, self.created = FakeIndex(new_style), None

    def has_index(self, name):
        return name in self.indexes

    def create_index(self, name, dimension, metric, spec):
        self.created = (name, dimension, metric, spec)
        self.indexes[name] = dimension

    def describe_index(self, name):
        return NS(dimension=self.indexes[name], host="fake-host")

    def Index(self, host):
        assert host == "fake-host"
        return self.idx


def run(c):
    return asyncio.run(c)


def store(dim=fakes.DIM, **kw):
    pc = FakePC(dim=dim, **kw)
    return PineconeStore("k", "mini-rag", dim, pc=pc), pc


def pt(doc, pos, vec, source="a.md"):
    return Point(point_id_for(doc, pos), vec, {"doc_id": doc, "source": source, "title": "T", "section": "S", "position": pos, "text": f"chunk {pos}"})


def test_creates_index_when_missing_and_is_idempotent():
    s, pc = store()
    run(s.ensure_ready())
    assert pc.created[:3] == ("mini-rag", fakes.DIM, "cosine")
    pc.created = None
    s2 = PineconeStore("k", "mini-rag", fakes.DIM, pc=pc)
    run(s2.ensure_ready())
    assert pc.created is None  # existing index reused


def test_dimension_mismatch_reported():
    s, _ = store(dim=8, existing=True)
    s.dim = 1024
    with pytest.raises(UpstreamError, match="EMBED_DIM"):
        run(s.ensure_ready())


@pytest.mark.parametrize("new_style", [True, False])
def test_roundtrip_stale_delete_and_listing(new_style):
    async def go():
        s, pc = store(new_style=new_style)
        await s.ensure_ready()
        a, b = doc_id_for("a.md"), doc_id_for("b.md")
        await s.upsert([pt(a, 0, [1.0] + [0.0] * (fakes.DIM - 1)), pt(a, 1, [0.0, 1.0] + [0.0] * (fakes.DIM - 2)), pt(a, 2, [0.0, 0.0, 1.0] + [0.0] * (fakes.DIM - 3))])
        await s.upsert([pt(a, 0, [1.0] + [0.0] * (fakes.DIM - 1))])  # same id -> overwrite
        await s.upsert([pt(b, 0, [0.5] * fakes.DIM, "b.md")])
        assert set(pc.idx.data) == {f"{a}#0", f"{a}#1", f"{a}#2", f"{b}#0"}
        assert [(d["source"], d["chunks"]) for d in await s.list_docs()] == [("a.md", 3), ("b.md", 1)]

        hits = await s.search([1.0] + [0.0] * (fakes.DIM - 1), 3)
        assert hits[0].payload["text"] == "chunk 0" and len(hits[0].vector) == fakes.DIM
        assert pc.idx.query_kwargs["include_values"] and pc.idx.query_kwargs["include_metadata"]
        only_b = await s.search([1.0] + [0.0] * (fakes.DIM - 1), 5, source="b.md")
        assert pc.idx.query_kwargs["filter"] == {"source": {"$eq": "b.md"}} and [h.payload["source"] for h in only_b] == ["b.md"]

        await s.delete_stale(a, 1)
        assert set(pc.idx.data) == {f"{a}#0", f"{b}#0"}
        await s.delete_doc(a)
        assert [d["source"] for d in await s.list_docs()] == ["b.md"]

    run(go())


def test_sdk_errors_become_upstream_errors():
    s, pc = store()
    run(s.ensure_ready())
    pc.idx.query = lambda **kw: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(UpstreamError, match="pinecone"):
        run(s.search([0.0] * fakes.DIM, 3))


def test_full_pipeline_on_pinecone_adapter():
    data = Path(__file__).resolve().parent.parent / "data"

    async def go():
        s, _ = store()
        await s.ensure_ready()
        svc = RagService(Settings(relevance_threshold=0.3), fakes.HashEmbedder(), fakes.KeywordReranker(), fakes.ScriptedLLM(), s)
        for f in sorted(data.glob("*.md")):
            await svc.ingest(f.read_text(encoding="utf-8"), f.name)
        n_chunks = sum(d["chunks"] for d in await svc.documents())
        again = await svc.ingest((data / "orbit-product-faq.md").read_text(encoding="utf-8"), "orbit-product-faq.md")
        assert sum(d["chunks"] for d in await svc.documents()) == n_chunks  # re-ingest is idempotent
        return await svc.query("How long are Orbit backups retained?"), again

    r, _ = run(go())
    assert not r.no_answer and any("retained for 35 days" in s.text for s in r.sources)


def test_backend_selection():
    assert Settings(pinecone_api_key="x").backend == "pinecone"
    assert Settings(qdrant_url="https://q").backend == "qdrant"
    assert Settings().backend == "pinecone"
    assert Settings(qdrant_url="https://q", pinecone_api_key="x").backend == "pinecone"
    assert Settings(vector_db="qdrant", pinecone_api_key="x").backend == "qdrant"
    assert Settings(cohere_api_key="c", groq_api_key="g", pinecone_api_key="p").missing_credentials() == []
