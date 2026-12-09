"""FastAPI app: JSON API under /api, static single-page frontend at /."""
from __future__ import annotations

import io
import logging
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings
from .interfaces import ConfigError, UpstreamError
from .pipeline import RagService
from .providers import CohereEmbedder, CohereReranker, GroqLLM
from .schemas import IngestRequest, IngestResponse, QueryRequest, QueryResponse, SourceOut
from .pinecone_store import PineconeStore
from .vectorstore import QdrantStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("rag.api")

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "static"
SAMPLE_DIR = ROOT / "data"
ALLOWED_EXT = {".txt", ".md", ".markdown", ".pdf"}


class RateLimiter:
    """Tiny in-memory sliding window per client IP (protects the free-tier keys)."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, request: Request) -> None:
        if self.per_minute <= 0:
            return
        fwd = request.headers.get("x-forwarded-for")
        ip = fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")
        now = time.monotonic()
        q = self.hits[ip]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.per_minute:
            retry = max(1, int(60 - (now - q[0])))
            raise HTTPException(429, f"Rate limit reached ({self.per_minute}/min). Retry in {retry}s.", headers={"Retry-After": str(retry)})
        q.append(now)


def build_store(settings: Settings):
    if settings.backend == "pinecone":
        return PineconeStore(
            settings.pinecone_api_key, settings.pinecone_index, settings.embed_dim,
            settings.pinecone_cloud, settings.pinecone_region,
        )
    return QdrantStore(settings.qdrant_url, settings.qdrant_api_key, settings.collection, settings.embed_dim)


def build_service(settings: Settings, client: httpx.AsyncClient) -> RagService:
    return RagService(
        settings,
        CohereEmbedder(client, settings.cohere_api_key, settings.embed_model),
        CohereReranker(client, settings.cohere_api_key, settings.rerank_model),
        GroqLLM(client, settings.groq_api_key, settings.llm_model),
        build_store(settings),
    )


def extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(415, f"Unsupported file type '{ext or '?'}'. Use .txt, .md or .pdf.")
    if ext == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(data))
            return "\n\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(422, f"Could not read PDF: {type(exc).__name__}") from exc
    return data.decode("utf-8", errors="replace")


def create_app(service: RagService | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    state: dict = {"service": service, "ready": False, "error": None}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = None
        if state["service"] is None:
            missing = settings.missing_credentials()
            if missing:
                state["error"] = "Missing configuration: " + ", ".join(missing)
                log.error(state["error"])
            else:
                client = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))
                state["service"] = build_service(settings, client)
        if state["service"] is not None:
            try:
                await state["service"].store.ensure_ready()
                state["ready"] = True
                log.info("vector store ready")
            except Exception as exc:  # noqa: BLE001 - keep the UI up, report via /api/health
                state["error"] = str(exc)
                log.error("vector store not ready: %s", exc)
        yield
        if state["service"] is not None:
            await state["service"].store.close()
        if client is not None:
            await client.aclose()

    app = FastAPI(title="Mini RAG", version="1.0.0", lifespan=lifespan)
    limiter = RateLimiter(settings.rate_limit_per_min)

    def svc() -> RagService:
        if state["service"] is None:
            raise ConfigError(state["error"] or "Service not configured")
        if not state["ready"]:
            raise UpstreamError(settings.backend, state["error"] or "vector store not ready")
        return state["service"]

    # ------------------------------------------------------------ middleware
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request.state.rid = rid
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001
            log.exception("unhandled error rid=%s %s %s", rid, request.method, request.url.path)
            response = JSONResponse({"error": "internal_error", "detail": "Something went wrong.", "request_id": rid}, status_code=500)
        response.headers["X-Request-ID"] = rid
        if request.url.path.startswith("/api"):
            log.info("rid=%s %s %s -> %d (%.0f ms)", rid, request.method, request.url.path, response.status_code, (time.perf_counter() - t0) * 1000)
        return response

    # -------------------------------------------------------- error handlers
    @app.exception_handler(UpstreamError)
    async def _upstream(request: Request, exc: UpstreamError):
        log.error("upstream failure rid=%s %s", request.state.rid, exc)
        return JSONResponse({"error": "upstream_error", "provider": exc.provider, "detail": exc.detail, "request_id": request.state.rid}, status_code=502)

    @app.exception_handler(ConfigError)
    async def _config(request: Request, exc: ConfigError):
        return JSONResponse({"error": "not_configured", "detail": str(exc), "request_id": request.state.rid}, status_code=503)

    @app.exception_handler(ValueError)
    async def _value(request: Request, exc: ValueError):
        return JSONResponse({"error": "bad_request", "detail": str(exc), "request_id": request.state.rid}, status_code=400)

    # ---------------------------------------------------------------- routes
    @app.get("/api/health")
    async def health():
        return {
            "ok": state["ready"],
            "error": None if state["ready"] else state["error"],
            "config": {
                "embed_model": settings.embed_model,
                "rerank_model": settings.rerank_model,
                "llm_model": settings.llm_model,
                "vector_db": settings.backend,
                "collection": settings.pinecone_index if settings.backend == "pinecone" else settings.collection,
                "chunk_tokens": settings.chunk_tokens,
                "chunk_overlap_pct": settings.chunk_overlap_pct,
                "fetch_k": settings.fetch_k,
                "mmr_k": settings.mmr_k,
                "mmr_lambda": settings.mmr_lambda,
                "rerank_top_n": settings.rerank_top_n,
                "relevance_threshold": settings.relevance_threshold,
            },
        }

    @app.get("/api/documents")
    async def documents():
        return {"documents": await svc().documents()}

    @app.delete("/api/documents/{doc_id}")
    async def delete_document(doc_id: str, request: Request):
        limiter.check(request)
        await svc().delete_document(doc_id)
        return {"deleted": doc_id}

    def _check_size(text: str) -> None:
        if len(text) > settings.max_chars:
            raise HTTPException(413, f"Document too large ({len(text):,} chars; max {settings.max_chars:,}).")

    @app.post("/api/ingest", response_model=IngestResponse)
    async def ingest(body: IngestRequest, request: Request):
        limiter.check(request)
        _check_size(body.text)
        r = await svc().ingest(body.text, body.source, body.title)
        return IngestResponse(**r.__dict__)

    @app.post("/api/ingest/file", response_model=IngestResponse)
    async def ingest_file(request: Request, file: UploadFile = File(...), title: str | None = Form(None)):
        limiter.check(request)
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, f"File too large (max {settings.max_upload_bytes // 1_000_000} MB).")
        name = file.filename or "upload.txt"
        text = extract_text(name, data)
        if len(text.strip()) < 20:
            raise HTTPException(422, "No extractable text found in the file.")
        _check_size(text)
        r = await svc().ingest(text, name[:120], (title or None))
        return IngestResponse(**r.__dict__)

    @app.post("/api/ingest/samples")
    async def ingest_samples(request: Request):
        limiter.check(request)
        files = sorted(SAMPLE_DIR.glob("*.md"))
        if not files:
            raise HTTPException(404, "No sample documents bundled.")
        out = []
        for f in files:
            r = await svc().ingest(f.read_text(encoding="utf-8"), f.name)
            out.append({"source": r.source, "chunks": r.chunks})
        return {"ingested": out}

    @app.post("/api/query", response_model=QueryResponse)
    async def query(body: QueryRequest, request: Request):
        limiter.check(request)
        r = await svc().query(body.question, body.source)
        return QueryResponse(
            answer=r.answer,
            no_answer=r.no_answer,
            sources=[SourceOut(**s.__dict__) for s in r.sources],
            timings_ms=r.timings_ms,
            usage=r.usage,
            warning=r.warning,
        )

    # static frontend last so /api/* wins
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
    return app


app = create_app()
