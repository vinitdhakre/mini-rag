# Mini RAG

A small, production-minded Retrieval-Augmented Generation app: paste or upload text, it is chunked, embedded and stored in a **hosted vector DB**, and questions are answered by an LLM using **MMR retrieval → reranking → grounded answer with inline `[n]` citations**, plus per-request timing and token/cost estimates and a graceful "no answer" path.

Built for the Predusk / ProcessVenue *AI Intern* take-home ("Mini RAG").

| | |
|---|---|
| **Live URL** | `ADD-YOUR-LIVE-URL-HERE` |
| **Repo** | `ADD-YOUR-GITHUB-URL-HERE` |
| **Resume** | `ADD-YOUR-RESUME-LINK-HERE` |

> Fill the three links above before submitting (see [Deploy](#deploy)).

---

## Architecture

```mermaid
flowchart LR
  subgraph Browser
    UI[Single-page UI<br/>paste / upload / ask]
  end
  subgraph FastAPI["FastAPI service (Render / Docker)"]
    API[/api/ingest · /api/query/]
    CH[Chunker<br/>~1000 tok, 12% overlap<br/>section-aware]
    MMR[MMR<br/>fetch 20 → keep 8]
    RR_[Threshold + prompt builder]
  end
  UI -->|text / file| API --> CH
  CH -->|chunks| EMB1[Cohere embed-v3<br/>search_document]
  EMB1 -->|1024-d vectors + metadata| QD[(Qdrant Cloud<br/>cosine)]
  UI -->|question| API
  API --> EMB2[Cohere embed-v3<br/>search_query] --> QD
  QD -->|top 20 + vectors| MMR --> RER[Cohere Rerank v3.5<br/>top 4]
  RER --> RR_ --> LLM[Groq · Llama 3.3 70B]
  LLM -->|answer with cites| API -->|answer, sources, timings, cost| UI
```

**Ingest:** text → section-aware chunks (800–1,200 tokens, 10–15 % overlap) → Cohere embeddings → upsert to Qdrant with metadata.
**Query:** embed question → Qdrant top-20 (with vectors) → **MMR** to 8 → **Cohere Rerank** to 4 → drop passages below the relevance threshold → LLM answers *only* from the numbered passages → citations are validated and rendered.

## Stack

| Concern | Choice | Why |
|---|---|---|
| Backend | FastAPI (Python 3.12, async) | Fast to build, typed request/response models |
| Vector DB | Qdrant Cloud (free tier) | Hosted, cosine search returns vectors (needed for MMR) |
| Embeddings + reranker | Cohere `embed-english-v3.0` + `rerank-v3.5` | One key for both; distinct `search_document` / `search_query` modes |
| LLM | Groq `llama-3.3-70b-versatile` | Fast, free tier, OpenAI-compatible API |
| Frontend | One static HTML page (vanilla JS) | No build step; keys never reach the browser |
| Hosting | Render (free) or any Docker host | `render.yaml` and `Dockerfile` included |

## Parameters

All are environment variables (see `.env.example`); defaults are what the evaluation uses.

| Parameter | Default | Meaning |
|---|---|---|
| `CHUNK_TOKENS` | 1000 | Target chunk size (assignment: 800–1,200) |
| `CHUNK_OVERLAP_PCT` | 0.12 | Overlap between consecutive chunks (assignment: 10–15 %) |
| `FETCH_K` | 20 | Candidates retrieved from Qdrant |
| `MMR_K` / `MMR_LAMBDA` | 8 / 0.7 | Candidates kept after MMR / relevance-vs-diversity trade-off |
| `RERANK_TOP_N` | 4 | Passages sent to the LLM after reranking |
| `RELEVANCE_THRESHOLD` | 0.10 | Rerank score under which the app answers "no answer" without calling the LLM |
| LLM | `temperature=0.1`, `max_tokens=600` | Low temperature for grounded answers |

**Chunking details.** Markdown headings define sections; text is cut into sentence/line units and packed greedily to the target size. The next chunk starts with the trailing units of the previous one that fit in the overlap budget, so facts at a boundary appear in both chunks. Tokens are *estimated* as `characters / 4` (no tokenizer download needed on locked-down hosts). Measured on the bundled samples: chunks of ~1,000 tokens with ~11 % overlap; the final chunk of a document is shorter.

**Retriever.** Qdrant returns the top 20 with their vectors; MMR (`λ·sim(q,d) − (1−λ)·max sim(d, selected)`) selects 8 diverse candidates; the reranker then orders them by true query–passage relevance.

**Citations.** Passages are numbered `[1]…[n]` in the prompt. The model is told to cite each claim; the server rewrites `[1, 2]` to `[1][2]`, **removes numbers that don't map to a passage**, flags answers that cite nothing, and the UI makes each `[n]` clickable (highlights the matching source card). Each source card shows the best-matching snippet, with the full chunk one click away.

**No-answer handling (three layers).** (1) empty index → friendly message; (2) best rerank score below `RELEVANCE_THRESHOLD` → no LLM call, the two closest passages are shown for transparency; (3) the LLM is instructed to reply `NO_ANSWER` when the passages don't contain the answer.

## Index config / schema (Qdrant)

| Item | Value |
|---|---|
| Collection | `mini_rag_chunks` (`QDRANT_COLLECTION`) |
| Vector | size **1024** (`EMBED_DIM`, matches `embed-english-v3.0`), **cosine** |
| Payload | `doc_id, source, title, section, sections[], position, total_chunks, char_start, char_end, token_estimate, text` |
| Payload indexes | keyword `doc_id`, keyword `source`, integer `position` |
| Point ID | `uuid5(doc_id:position)` where `doc_id = uuid5(source name)` |

**Upsert strategy.** IDs are deterministic, so re-indexing a document with the same name *overwrites* its chunks in place (idempotent, no duplicates, no window where the document is missing). Afterwards chunks with `position ≥ new_chunk_count` are deleted, so a shortened document leaves no stale tail. A different name creates a separate document. On startup the app creates the collection if absent and refuses to run against a collection whose dimension differs from `EMBED_DIM`.

## API

| Method & path | Purpose |
|---|---|
| `GET /api/health` | Readiness, config in use, and a precise error if keys/Qdrant are missing (always HTTP 200) |
| `POST /api/ingest` `{text, source?, title?}` | Index pasted text |
| `POST /api/ingest/file` (multipart) | Index `.txt` / `.md` / `.pdf` (≤ 2 MB) |
| `POST /api/ingest/samples` | Index the 3 bundled sample documents |
| `GET /api/documents` · `DELETE /api/documents/{doc_id}` | List / remove indexed documents |
| `POST /api/query` `{question, source?}` | Answer + sources + `timings_ms` + `usage` (tokens, est. cost) |

Production-minded details: API keys server-side only; typed validation (422); consistent JSON errors (`upstream_error` → 502, `not_configured` → 503); retries with exponential backoff on 429/5xx (honours `Retry-After`); per-IP rate limit; upload size/type limits; request-ID header and structured logs; the UI never uses `innerHTML` (no XSS from document content); retrieved text is treated as untrusted in the prompt.

**Cost estimate.** `embed tokens × price + 1 rerank search × price + LLM in/out tokens (from the provider's usage) × price`, using a price table you can override (`PRICE_*` env vars). It is a *rough* list-price estimate; on free tiers the real cost is $0.

## Quick start

```bash
git clone <this repo> && cd mini-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # fill in the four keys
uvicorn app.main:app --reload   # open http://localhost:8000
```
Click **Load sample docs**, then ask e.g. *"How long are Orbit backups retained?"*.

Keys: [Cohere](https://dashboard.cohere.com/api-keys) · [Groq](https://console.groq.com/keys) · [Qdrant Cloud](https://cloud.qdrant.io) (create a free cluster, copy its URL and API key).

## Deploy

**Render (free):** push to GitHub → Render → *New → Blueprint* → pick the repo (`render.yaml` is picked up) → set the four secret env vars → deploy. Health check: `/api/health`.
**Docker:** `docker build -t mini-rag . && docker run -p 8000:8000 --env-file .env mini-rag`.
Free hosts spin down when idle, so open the URL once shortly before submitting to warm it up.

## Evaluation

Gold set: [`eval/gold.json`](eval/gold.json) — 5 Q/A pairs over the bundled sample documents (+1 unanswerable question to test the no-answer path). Each item has an *evidence phrase* (must appear in a retrieved chunk) and required answer facts.

| # | Question | Reference answer | Source doc |
|---|---|---|---|
| Q1 | How many days per week can employees work remotely, and what must they complete first? | Up to three days per week, after the 60-day onboarding programme | helios-remote-work-policy |
| Q2 | What are the acknowledgement time and update frequency for a SEV1 incident? | Acknowledge within 5 minutes; updates at least every 30 minutes | helios-incident-response-runbook |
| Q3 | How much does the Orbit Team plan cost per seat, and how long are logs retained on it? | $24 per seat per month; 30 days | orbit-product-faq |
| Q4 | How long are Orbit database backups retained? | 35 days | orbit-product-faq |
| Q5 | When does the weekly on-call handoff happen? | Every Monday at 10:00 UTC | helios-incident-response-runbook |
| N1 | What is Helios Labs' parental leave policy? *(not in any document)* | graceful "no answer" | — |

Run it against your deployment (it writes `eval/RESULTS.md`):

```bash
python -m eval.run_eval --base-url https://<your-live-url>
```

Metrics: **hit@n** (evidence phrase in a retrieved passage = recall), **P@1** (top reranked passage holds the evidence), **MRR**, **answer success** (all required facts present *and* a cited passage contains the evidence), and no-answer correctness.

### Results

> **TO FILL IN:** run the command above with your real keys and paste the table from `eval/RESULTS.md` here. (The numbers must come from your own run; none are claimed in this repo.)

The sample corpus is tiny (≈6 chunks), so retrieval is easy by construction; treat the numbers as a smoke test of the whole pipeline rather than a benchmark.

## Tests

```bash
pytest -q        # 39 tests, fully offline
```
Covers the chunker (size, overlap, metadata, hard splits), MMR, the pipeline (idempotent upserts, stale-chunk removal, citation sanitising, no-answer paths), the API (validation, uploads, rate limit, unconfigured state), the Cohere/Groq adapters against mocked HTTP (batching, retries), and the Qdrant adapter against the real client library in in-memory mode. The offline tests use fake embedder/reranker/LLM, so they verify the logic, **not the answer quality of the real models**.

## Remarks

**Limits & trade-offs**
- Free-tier quotas apply: Cohere trial keys are rate-limited and not licensed for commercial use, Groq has per-minute token limits, and Qdrant/Render free instances may pause when idle. The app retries on 429, and the eval script spaces its calls (`--delay`).
- One shared index with no user accounts: anyone with the URL can add/delete documents. The per-IP rate limit and size caps limit abuse, but a real product would need auth and per-tenant collections (or payload filters).
- Token counts for chunk sizing are estimated (`chars/4`), not exact; LLM token counts come from the provider's usage field. Costs are list-price estimates.
- The rerank threshold (0.10) was chosen conservatively, not tuned on a large set; very short or oddly phrased queries can fall below it and trigger a (safe) no-answer.
- Scanned PDFs without a text layer are not supported (no OCR). The in-memory rate limiter is per process.
- Answer generation is a single LLM call; there is no multi-turn memory or query rewriting.

**What I'd do next**
- Hybrid retrieval (BM25 + dense) and query rewriting; tune `FETCH_K`/`λ`/threshold on a larger gold set; LLM-as-judge faithfulness checks.
- Streaming answers; exact tokenizer-based chunk sizing; semantic chunking for unstructured text.
- Auth + per-user collections, background ingestion for large files, structured tracing (e.g. OpenTelemetry) and alerting.

## Attribution

Written from scratch for this assessment; no boilerplate repository was copied. Third-party libraries: FastAPI, Uvicorn, HTTPX, qdrant-client, NumPy, pypdf, python-dotenv, pytest. The sample documents in `data/` are fictional text written for this demo. Hosted services: Cohere (embeddings, rerank), Groq (LLM), Qdrant Cloud (vector DB). The MMR formula is from Carbonell & Goldstein (1998).
