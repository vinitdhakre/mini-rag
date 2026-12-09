import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.pipeline import RagService
from tests.fakes import HashEmbedder, KeywordReranker, MemoryStore, ScriptedLLM


@pytest.fixture()
def client():
    settings = Settings(relevance_threshold=0.3, rate_limit_per_min=1000, max_upload_bytes=50_000)
    svc = RagService(settings, HashEmbedder(), KeywordReranker(), ScriptedLLM(), MemoryStore())
    with TestClient(create_app(svc, settings)) as c:
        yield c


TEXT = "# Guide\n\n## Backups\n\nBackups are retained for 35 days and stored in the same region as the primary data."


def test_frontend_and_health(client):
    assert client.get("/").status_code == 200
    h = client.get("/api/health").json()
    assert h["ok"] is True and h["config"]["chunk_tokens"] == 1000


def test_ingest_query_delete_flow(client):
    r = client.post("/api/ingest", json={"text": TEXT, "source": "guide.md"})
    assert r.status_code == 200 and r.json()["chunks"] == 1
    assert "X-Request-ID" in r.headers
    docs = client.get("/api/documents").json()["documents"]
    assert docs[0]["source"] == "guide.md"

    q = client.post("/api/query", json={"question": "How long are backups retained?"})
    body = q.json()
    assert q.status_code == 200 and not body["no_answer"]
    assert body["sources"][0]["source"] == "guide.md" and body["sources"][0]["section"] == "Backups"
    assert "total" in body["timings_ms"] and body["usage"]["est_cost_usd"] >= 0

    assert client.delete(f"/api/documents/{docs[0]['doc_id']}").status_code == 200
    assert client.get("/api/documents").json()["documents"] == []


def test_validation_errors(client):
    assert client.post("/api/ingest", json={"text": "short"}).status_code == 422
    assert client.post("/api/query", json={"question": "a"}).status_code == 422


def test_file_upload_and_rejections(client):
    ok = client.post("/api/ingest/file", files={"file": ("notes.md", TEXT.encode(), "text/markdown")})
    assert ok.status_code == 200 and ok.json()["source"] == "notes.md"
    assert client.post("/api/ingest/file", files={"file": ("x.exe", b"abc" * 20, "application/octet-stream")}).status_code == 415
    assert client.post("/api/ingest/file", files={"file": ("big.txt", b"a" * 60_000, "text/plain")}).status_code == 413
    assert client.post("/api/ingest/file", files={"file": ("empty.txt", b"  ", "text/plain")}).status_code == 422


def test_samples_endpoint_and_no_answer(client):
    assert client.post("/api/ingest/samples").status_code == 200
    r = client.post("/api/query", json={"question": "What is the parental leave policy?"}).json()
    assert r["no_answer"] is True


def test_rate_limit():
    settings = Settings(rate_limit_per_min=2)
    svc = RagService(settings, HashEmbedder(), KeywordReranker(), ScriptedLLM(), MemoryStore())
    with TestClient(create_app(svc, settings)) as c:
        codes = [c.post("/api/query", json={"question": "hello there"}).status_code for _ in range(3)]
    assert codes[-1] == 429


def test_unconfigured_app_reports_clearly(monkeypatch):
    for k in ("COHERE_API_KEY", "GROQ_API_KEY", "QDRANT_URL", "QDRANT_API_KEY", "PINECONE_API_KEY", "VECTOR_DB"):
        monkeypatch.delenv(k, raising=False)
    with TestClient(create_app(settings=Settings())) as c:
        h = c.get("/api/health").json()
        assert h["ok"] is False and "COHERE_API_KEY" in h["error"] and "PINECONE_API_KEY" in h["error"]
        assert c.get("/").status_code == 200  # first screen still loads
        r = c.post("/api/query", json={"question": "anything"})
        assert r.status_code == 503 and r.json()["error"] == "not_configured"
