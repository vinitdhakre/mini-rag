"""Minimal evaluation harness for the Mini RAG API.

Usage:
    python -m eval.run_eval --base-url http://localhost:8000           # ingest samples, run gold set
    python -m eval.run_eval --base-url https://<your-app> --no-ingest   # query an already-loaded deployment

Metrics (per answerable question, then averaged):
    hit@n      the evidence phrase appears in at least one passage given to the LLM (retrieval recall)
    P@1        the top reranked passage contains the evidence (retrieval precision at 1)
    MRR        1 / rank of the first passage that contains the evidence
    success    answer contains every required fact AND cites a passage that contains the evidence
    no-answer  the unanswerable question yields the graceful no-answer response

Writes eval/RESULTS.md with the measured numbers.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def post(client: httpx.Client, path: str, payload: dict | None = None, retries: int = 4) -> dict:
    for attempt in range(retries + 1):
        r = client.post(path, json=payload) if payload is not None else client.post(path)
        if r.status_code == 429 or r.status_code >= 500:
            if attempt < retries:
                wait = float(r.headers.get("retry-after", 10))
                print(f"  ... {r.status_code}, waiting {wait:.0f}s", file=sys.stderr)
                time.sleep(wait)
                continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("unreachable")


def judge(item: dict, resp: dict) -> dict:
    evidence = norm(item["evidence"])
    sources = resp["sources"]
    ranks = [i for i, s in enumerate(sources, 1) if evidence in norm(s["text"])]
    answer = resp["answer"]
    facts_ok = all(any(norm(alt) in norm(answer) for alt in group) for group in item["answer_must_include"])
    cited_ok = any(evidence in norm(s["text"]) and s["cited"] for s in sources)
    return {
        "id": item["id"],
        "hit": bool(ranks) and not resp["no_answer"],
        "p1": bool(ranks) and ranks[0] == 1 and not resp["no_answer"],
        "rr": (1 / ranks[0]) if ranks and not resp["no_answer"] else 0.0,
        "success": facts_ok and cited_ok and not resp["no_answer"],
        "facts_ok": facts_ok,
        "cited_ok": cited_ok,
        "no_answer": resp["no_answer"],
        "total_ms": resp["timings_ms"]["total"],
        "cost": resp["usage"]["est_cost_usd"],
        "answer": answer,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--no-ingest", action="store_true", help="skip loading the bundled sample docs")
    ap.add_argument("--delay", type=float, default=7.0, help="seconds between questions (trial rerank keys allow ~10 calls/min)")
    args = ap.parse_args()

    gold = json.loads((HERE / "gold.json").read_text(encoding="utf-8"))
    with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=90) as client:
        health = client.get("/api/health").json()
        if not health["ok"]:
            print("Backend not ready:", health["error"], file=sys.stderr)
            return 2
        if not args.no_ingest:
            print("Indexing sample documents ...")
            print(" ", post(client, "/api/ingest/samples")["ingested"])

        results = []
        for item in gold["questions"]:
            print(f"{item['id']}: {item['question']}")
            resp = post(client, "/api/query", {"question": item["question"]})
            res = judge(item, resp)
            results.append(res)
            print(f"   success={res['success']} hit={res['hit']} P@1={res['p1']}  {res['total_ms']} ms")
            time.sleep(args.delay)

        negatives = []
        for item in gold["negative_questions"]:
            print(f"{item['id']}: {item['question']}")
            resp = post(client, "/api/query", {"question": item["question"]})
            negatives.append({"id": item["id"], "ok": resp["no_answer"], "answer": resp["answer"]})
            print(f"   graceful no-answer={resp['no_answer']}")
            time.sleep(args.delay)

    n = len(results)
    avg = lambda key: sum(float(r[key]) for r in results) / n  # noqa: E731
    summary = {
        "hit": avg("hit"), "p1": avg("p1"), "mrr": avg("rr"), "success": avg("success"),
        "latency": avg("total_ms"), "cost": avg("cost"),
        "no_answer": sum(x["ok"] for x in negatives), "no_answer_n": len(negatives),
    }
    cfg = health["config"]
    lines = [
        "# Evaluation results",
        "",
        f"Run: {dt.datetime.now().strftime('%Y-%m-%d %H:%M')} against `{args.base_url}`",
        f"Models: embed `{cfg['embed_model']}`, rerank `{cfg['rerank_model']}`, LLM `{cfg['llm_model']}`",
        f"Params: chunk≈{cfg['chunk_tokens']} tokens, overlap {cfg['chunk_overlap_pct']:.0%}, fetch_k={cfg['fetch_k']}, "
        f"MMR k={cfg['mmr_k']} λ={cfg['mmr_lambda']}, rerank top_n={cfg['rerank_top_n']}, threshold={cfg['relevance_threshold']}",
        "",
        "| Metric | Value |", "|---|---|",
        f"| Retrieval hit@n (recall of gold evidence) | {summary['hit']:.0%} ({sum(r['hit'] for r in results)}/{n}) |",
        f"| Precision@1 (top reranked passage has evidence) | {summary['p1']:.0%} ({sum(r['p1'] for r in results)}/{n}) |",
        f"| MRR of first evidence passage | {summary['mrr']:.2f} |",
        f"| Answer success (facts + valid citation) | {summary['success']:.0%} ({sum(r['success'] for r in results)}/{n}) |",
        f"| Graceful no-answer on unanswerable question | {summary['no_answer']}/{summary['no_answer_n']} |",
        f"| Mean latency per query | {summary['latency']:.0f} ms |",
        f"| Mean estimated cost per query | ${summary['cost']:.5f} |",
        "",
        "| ID | hit | P@1 | facts | cited evidence | answer |", "|---|---|---|---|---|---|",
    ]
    for r in results:
        a = r["answer"].replace("\n", " ").replace("|", "/")
        lines.append(f"| {r['id']} | {'✓' if r['hit'] else '✗'} | {'✓' if r['p1'] else '✗'} | {'✓' if r['facts_ok'] else '✗'} | {'✓' if r['cited_ok'] else '✗'} | {a[:140]} |")
    out = HERE / "RESULTS.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSuccess {summary['success']:.0%}, hit@n {summary['hit']:.0%}, P@1 {summary['p1']:.0%}, MRR {summary['mrr']:.2f}")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
