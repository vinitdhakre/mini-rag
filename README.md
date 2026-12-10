# Mini RAG

A small, production-minded Retrieval-Augmented Generation app: paste or upload text, it is chunked, embedded and stored in a **hosted vector DB**, and questions are answered by an LLM using **MMR retrieval → reranking → grounded answer with inline `[n]` citations**, plus per-request timing and token/cost estimates and a graceful "no answer" path.

Built for the Predusk / ProcessVenue *AI Intern* take-home ("Mini RAG").

| | |
|---|---|
| **Live URL** | https://mini-rag-hgax.onrender.com |
| **Repo** | https://github.com/vinitdhakre/mini-rag |
| **Resume** | [Resume (Google Drive)](https://drive.google.com/file/d/1Mx0fF-mOfkT_-OxeUSmrIxZJm9-_Mioe/view?usp=drivesdk) |

> The free Render instance sleeps when idle, so the first load can take up to a minute.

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
  EMB1 -->|1024-d vectors + metadata| QD[(Pinecone serverless<br/>cosine)]
  UI -->|question| API
  API --> EMB2[Cohere embed-v3<br/>search_query] --> QD
  QD -->|top 20 + vectors| MMR --> RER[Cohere Rerank v3.5<br/>top 4]
  RER --> RR_ --> LLM[Groq · gpt-oss-120b]
  LLM -->|answer with cites| API -->|answer, sources, timings, cost| UI
```

**Ingest:** text → section-aware chunks (800–1,200 tokens, 10–15 % overlap) → Cohere embeddings → upsert to Pinecone with metadata.
**Query:** embed question → Pinecone top-20 (with vectors) → **MMR** to 8 → **Cohere Rerank** to 4 → drop passages below the relevance threshold → LLM answers *only* from the numbered passages → citations are validated and rendered.

## Stack

| Concern | Choice | Why |
|---|---|---|
| Backend | FastAPI (Python 3.12, async) | Fast to build, typed request/response models |
| Vector DB | Pinecone serverless (free Starter plan) | Hosted; queries can return the stored vectors, which MMR needs. A Qdrant Cloud adapter is also included (`VECTOR_DB=qdrant`) |
| Embeddings + reranker | Cohere `embed-english-v3.0` + `rerank-v3.5` | One key for both; distinct `search_document` / `search_query` modes |
| LLM | Groq `openai/gpt-oss-120b` | Fast, free tier, OpenAI-compatible API (it replaced `llama-3.3-70b-versatile`, which Groq retired in Aug 2026) |
| Frontend | One static HTML page (vanilla JS) | No build step; keys never reach the browser |
| Hosting | Render (free) or any Docker host | `render.yaml` and `Dockerfile` included |

## Parameters

All are environment variables (see `.env.example`); defaults are what the evaluation uses.

| Parameter | Default | Meaning |
|---|---|---|
| `CHUNK_TOKENS` | 1000 | Target chunk size (assignment: 800–1,200) |
| `CHUNK_OVERLAP_PCT` | 0.12 | Overlap between consecutive chunks (assignment: 10–15 %) |
| `FETCH_K` | 20 | Candidates retrieved from the vector DB |
| `MMR_K` / `MMR_LAMBDA` | 8 / 0.7 | Candidates kept after MMR / relevance-vs-diversity trade-off |
| `RERANK_TOP_N` | 4 | Passages sent to the LLM after reranking |
| `RELEVANCE_THRESHOLD` | 0.10 | Rerank score under which the app answers "no answer" without calling the LLM |
| LLM | `temperature=0.1`, `max_tokens=600` | Low temperature for grounded answers |

**Chunking details.** Markdown headings define sections; text is cut into sentence/line units and packed greedily to the target size. The next chunk starts with the trailing units of the previous one that fit in the overlap budget, so facts at a boundary appear in both chunks. Tokens are *estimated* as `characters / 4` (no tokenizer download needed on locked-down hosts). Measured on the bundled samples: chunks of ~1,000 tokens with ~11 % overlap; the final chunk of a document is shorter.

**Retriever.** The vector DB returns the top 20 with their vectors; MMR (`λ·sim(q,d) − (1−λ)·max sim(d, selected)`) selects 8 diverse candidates; the reranker then orders them by true query–passage relevance.

**Citations.** Passages are numbered `[1]…[n]` in the prompt. The model is told to cite each claim; the server rewrites `[1, 2]` to `[1][2]`, **removes numbers that don't map to a passage**, flags answers that cite nothing, and the UI makes each `[n]` clickable (highlights the matching source card). Each source card shows the best-matching snippet, with the full chunk one click away.

**No-answer handling (three layers).** (1) empty index → friendly message; (2) best rerank score below `RELEVANCE_THRESHOLD` → no LLM call, the two closest passages are shown for transparency; (3) the LLM is instructed to reply `NO_ANSWER` when the passages don't contain the answer.

## Index config / schema (Pinecone)

| Item | Value |
|---|---|
| Index | `mini-rag` (`PINECONE_INDEX`), created automatically on first start |
| Spec | serverless, `aws` / `us-east-1` (`PINECONE_CLOUD`, `PINECONE_REGION`; the free plan only offers this one) |
| Vector | dimension **1024** (`EMBED_DIM`, matches `embed-english-v3.0`), metric **cosine** |
| Vector ID | `<doc_id>#<position>`, where `doc_id = uuid5(source name)` |
| Metadata | `doc_id, source, title, section, sections[], position, total_chunks, char_start, char_end, token_estimate, text` |
| Namespace | default |

**Upsert strategy.** IDs are deterministic, so re-indexing a document with the same name *overwrites* its vectors in place (idempotent: no duplicates, and no moment where the document is missing). Afterwards, vectors with `position ≥ new_chunk_count` are deleted, so a shortened document leaves no stale tail. A different name creates a separate document. Serverless Pinecone cannot delete by metadata filter, so deletes list IDs by the `<doc_id>#` prefix and delete them by ID. On startup the app creates the index if absent and refuses to run against an index whose dimension differs from `EMBED_DIM`.

*Alternative backend:* set `VECTOR_DB=qdrant` plus `QDRANT_URL` / `QDRANT_API_KEY` to use Qdrant Cloud instead (cosine collection `mini_rag_chunks`, same payload fields, keyword indexes on `doc_id` and `source`, point ID `uuid5(doc_id:position)`).

## API

| Method & path | Purpose |
|---|---|
| `GET /api/health` | Readiness, config in use, and a precise error if keys or the vector DB are missing (always HTTP 200) |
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

Keys: [Cohere](https://dashboard.cohere.com/api-keys) · [Groq](https://console.groq.com/keys) · [Pinecone](https://app.pinecone.io) (free Starter plan → API Keys; the index is created for you).

## Deploy

**Render (free):** push to GitHub → Render → *New → Blueprint* → pick the repo (`render.yaml` is picked up) → set the three secret env vars (`COHERE_API_KEY`, `GROQ_API_KEY`, `PINECONE_API_KEY`) → deploy. Health check: `/api/health`.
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

Run by hand on the live deployment (10 Dec 2026) against the 3 bundled sample documents, using default parameters. Source of every value: the UI's answer, source cards and timing row. (`python -m eval.run_eval` automates the same checks.)

| # | Question | Answer correct | Cited `[1]` shows the evidence | Top rerank score | Latency |
|---|---|---|---|---|---|
| Q1 | Remote days per week + prerequisite | ✓ "three days… after the 60-day onboarding" | ✓ | 0.769 | 3,243 ms* |
| Q2 | SEV1 acknowledgement + update cadence | ✓ "within 5 minutes… every 30 minutes" | ✓ | 0.790 | 1,183 ms |
| Q3 | Orbit Team price + log retention | ✓ "$24 per seat per month… 30 days" | ✓ | 0.855 | 1,116 ms |
| Q4 | Orbit backup retention | ✓ "35 days" | ✓ | 0.808 | 871 ms |
| Q5 | On-call handoff time | ✓ "every Monday at 10:00 UTC" | ✓ | 0.752 | 1,165 ms |
| N1 | Parental leave (not in any document) | ✓ graceful "couldn't find an answer" | n/a | 0.355 | 1,300 ms |

**Success rate: 5/5 answerable questions answered correctly with a valid citation (the top-ranked passage held the evidence every time → P@1 5/5, MRR 1.0); 1/1 unanswerable question handled gracefully.** Mean latency over the five answerable questions ≈ 1.5 s (≈ 1.1 s excluding Q1); estimated cost ≈ $0.0022 per query (mostly the LLM prompt).

\* Q1 was the first query after a fresh load and its rerank call was slow (1.7 s); the later queries had reranks of ~0.13–0.17 s.

**Note on N1.** The best rerank score (0.355) was above `RELEVANCE_THRESHOLD` (0.10), so the retrieval gate did not stop it. The answer-grounding rule did: the LLM replied `NO_ANSWER` and the UI showed the friendly message plus the closest passages. This is the third "no answer" layer working as designed; the threshold layer catches clearly unrelated queries.

The sample corpus is tiny (6 chunks) and the questions are 5 hand-written ones, so retrieval is easy by construction and the sample size is small; treat the numbers as a smoke test of the whole pipeline rather than a benchmark.

## Tests

```bash
pytest -q        # 46 tests, fully offline
```
Covers the chunker (size, overlap, metadata, hard splits), MMR, the pipeline (idempotent upserts, stale-chunk removal, citation sanitising, no-answer paths), the API (validation, uploads, rate limit, unconfigured state), the Cohere/Groq adapters against mocked HTTP (batching, retries), the Qdrant adapter against the real client library in in-memory mode, and the Pinecone adapter against a fake of the SDK surface it uses (behaviour on the real service is checked by running the live eval). The offline tests use fake embedder/reranker/LLM, so they verify the logic, **not the answer quality of the real models**.

## Remarks

**Limits & trade-offs**
- Free-tier quotas apply: Cohere trial keys are rate-limited and not licensed for commercial use, Groq has per-minute token limits, and Pinecone and Render free instances may pause or sleep when idle. The app retries on 429, and the eval script spaces its calls (`--delay`).
- The first LLM I picked, `llama-3.3-70b-versatile`, turned out to be retired by Groq (HTTP 404 on the live site), so the default is now `openai/gpt-oss-120b`. That model emits citations as `【1】`; the server normalises these to `[1]`, and uses `reasoning_effort=low` with a 1,500-token budget so its hidden reasoning does not truncate answers.
- Pinecone serverless is eventually consistent: a document may take a second or two to become searchable right after indexing. I chose Pinecone because Qdrant Cloud had paused creation of new free clusters when I built this; the Qdrant adapter is kept and tested.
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

Written from scratch for this assessment; no boilerplate repository was copied. Third-party libraries: FastAPI, Uvicorn, HTTPX, pinecone, qdrant-client, NumPy, pypdf, python-dotenv, pytest. The sample documents in `data/` are fictional text written for this demo. Hosted services: Cohere (embeddings, rerank), Groq (LLM), Pinecone (vector DB). The MMR formula is from Carbonell & Goldstein (1998).
