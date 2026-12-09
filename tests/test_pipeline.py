import asyncio
from pathlib import Path

from app.config import Settings
from app.pipeline import NO_ANSWER_MESSAGE, RagService
from tests.fakes import HashEmbedder, KeywordReranker, MemoryStore, ScriptedLLM

DATA = Path(__file__).resolve().parent.parent / "data"


def make(llm=None, **overrides):
    s = Settings(**{"relevance_threshold": 0.3, **overrides})
    store = MemoryStore()
    return RagService(s, HashEmbedder(), KeywordReranker(), llm or ScriptedLLM(), store), store


def run(coro):
    return asyncio.run(coro)


def load_samples(svc):
    for f in sorted(DATA.glob("*.md")):
        run(svc.ingest(f.read_text(encoding="utf-8"), f.name))


def test_ingest_stores_metadata_and_is_idempotent():
    svc, store = make()
    text = (DATA / "orbit-product-faq.md").read_text(encoding="utf-8")
    r1 = run(svc.ingest(text, "orbit.md"))
    n = len(store.points)
    r2 = run(svc.ingest(text, "orbit.md"))
    assert r1.doc_id == r2.doc_id and len(store.points) == n == r1.chunks
    payload = next(iter(store.points.values())).payload
    for key in ("source", "title", "section", "position", "doc_id", "text", "char_start"):
        assert key in payload
    assert r1.usage["embed_tokens"] > 0 and "total" in r1.timings_ms


def test_reingest_shorter_doc_removes_stale_chunks():
    svc, store = make(chunk_tokens=100)
    long_text = "# T\n\n" + " ".join(f"Sentence number {i} is here." for i in range(200))
    r_long = run(svc.ingest(long_text, "a.md"))
    r_short = run(svc.ingest("# T\n\nOnly one short paragraph remains in this document now.", "a.md"))
    assert r_long.chunks > 2 and r_short.chunks == 1
    assert len(store.points) == 1


def test_query_returns_cited_answer_with_timings_and_cost():
    svc, _ = make()
    load_samples(svc)
    r = run(svc.query("How long are Orbit backups retained?"))
    assert not r.no_answer and "[1]" in r.answer
    assert r.sources and r.sources[0].cited
    assert r.sources[0].source == "orbit-product-faq.md"
    assert "retained for 35 days" in " ".join(s.text for s in r.sources)
    for stage in ("embed", "search", "mmr", "rerank", "llm", "total"):
        assert stage in r.timings_ms
    assert r.usage["llm_prompt_tokens"] > 0 and r.usage["est_cost_usd"] > 0


def test_llm_no_answer_sentinel_is_graceful():
    svc, _ = make()
    load_samples(svc)
    r = run(svc.query("What does the policy say about parental leave benefits?"))
    assert r.no_answer and r.answer == NO_ANSWER_MESSAGE


def test_low_relevance_skips_llm():
    llm = ScriptedLLM()
    svc, _ = make(llm=llm)
    load_samples(svc)
    r = run(svc.query("zzzz qqqq xxxx wwwww"))
    assert r.no_answer and llm.last_user == ""
    assert "llm" not in r.timings_ms


def test_empty_index_message():
    svc, _ = make()
    r = run(svc.query("anything at all"))
    assert r.no_answer and "No documents" in r.answer


def test_invalid_citations_are_stripped_and_grouped_ones_normalised():
    svc, _ = make(llm=ScriptedLLM("Backups last 35 days [1, 9]. Also [7]."))
    load_samples(svc)
    r = run(svc.query("How long are Orbit backups retained?"))
    assert "[9]" not in r.answer and "[7]" not in r.answer and "[1]" in r.answer


def test_uncited_answer_gets_warning():
    svc, _ = make(llm=ScriptedLLM("Backups last 35 days."))
    load_samples(svc)
    r = run(svc.query("How long are Orbit backups retained?"))
    assert r.warning and not any(s.cited for s in r.sources)


def test_source_filter_restricts_results():
    svc, _ = make()
    load_samples(svc)
    r = run(svc.query("How long are backups retained?", source="helios-remote-work-policy.md"))
    assert all(s.source == "helios-remote-work-policy.md" for s in r.sources)


def test_gold_questions_retrieve_evidence_offline():
    """Sanity check of the chunk -> MMR -> rerank path with fakes (not a quality claim about the real models)."""
    import json

    gold = json.loads((Path(__file__).resolve().parent.parent / "eval" / "gold.json").read_text())
    svc, _ = make(relevance_threshold=0.0)
    load_samples(svc)
    for item in gold["questions"]:
        r = run(svc.query(item["question"]))
        joined = " ".join(s.text.lower() for s in r.sources)
        assert item["evidence"].lower() in joined, item["id"]


def test_snippet_surfaces_the_supporting_sentence():
    from app.pipeline import best_snippet

    text = (DATA / "orbit-product-faq.md").read_text(encoding="utf-8")
    snip = best_snippet(text, "How long are Orbit database backups retained?")
    assert "retained for 35 days" in snip and len(snip) < 500
    svc, _ = make()
    load_samples(svc)
    r = run(svc.query("How long are Orbit backups retained?"))
    assert any("35 days" in s.snippet for s in r.sources)
