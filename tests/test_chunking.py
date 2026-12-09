from pathlib import Path

import pytest

from app.chunking import CHARS_PER_TOKEN, chunk_text, estimate_tokens

DATA = Path(__file__).resolve().parent.parent / "data"


def long_doc(paragraphs=60):
    body = []
    for i in range(paragraphs):
        body.append(f"Sentence {i} talks about topic {i}. It continues with more detail on item {i}. Finally it ends here.")
    return "# Title\n\n## Part A\n\n" + "\n\n".join(body[: paragraphs // 2]) + "\n\n## Part B\n\n" + "\n\n".join(body[paragraphs // 2 :])


def test_empty_text_gives_no_chunks():
    assert chunk_text("   \n ", "x") == []


def test_chunks_respect_size_and_positions():
    chunks = chunk_text(long_doc(), "doc.md", target_tokens=200, overlap_pct=0.12)
    assert len(chunks) > 3
    assert [c.position for c in chunks] == list(range(len(chunks)))
    for c in chunks:
        assert c.token_estimate <= 200 + 1
    assert all(c.source == "doc.md" and c.title == "Title" for c in chunks)


def test_overlap_is_within_budget_and_present():
    target, pct = 200, 0.12
    chunks = chunk_text(long_doc(), "doc.md", target_tokens=target, overlap_pct=pct)
    max_overlap = int(target * CHARS_PER_TOKEN * pct)
    overlaps = []
    for a, b in zip(chunks, chunks[1:]):
        shared = a.char_end - b.char_start
        assert shared <= max_overlap
        overlaps.append(max(shared, 0))
    assert sum(1 for o in overlaps if o > 0) >= len(overlaps) // 2  # most boundaries overlap


def test_chunk_text_matches_source_slice():
    text = long_doc()
    for c in chunk_text(text, "d", target_tokens=200):
        assert c.text == text[c.char_start : c.char_end]


def test_sections_are_tracked():
    chunks = chunk_text(long_doc(), "doc.md", target_tokens=200)
    assert chunks[0].section in {"Title", "Part A"}
    assert "Part B" in {c.section for c in chunks}
    assert any(len(c.sections) > 1 for c in chunks)  # a chunk straddling the A/B boundary


def test_unbroken_text_is_hard_split():
    chunks = chunk_text("x" * 20_000, "blob", target_tokens=200)
    assert len(chunks) > 20
    assert all(len(c.text) <= 200 * CHARS_PER_TOKEN for c in chunks)


def test_no_headings_uses_source_as_title():
    chunks = chunk_text("Just one plain paragraph without any heading in it at all.", "notes.txt")
    assert len(chunks) == 1 and chunks[0].title == "notes.txt" and chunks[0].section == "notes.txt"


def test_invalid_params():
    with pytest.raises(ValueError):
        chunk_text("hello world " * 20, "x", overlap_pct=0.9)


def test_bundled_samples_chunk_within_assignment_range():
    for f in DATA.glob("*.md"):
        chunks = chunk_text(f.read_text(encoding="utf-8"), f.name, target_tokens=1000, overlap_pct=0.12)
        assert chunks, f
        for c in chunks:
            assert estimate_tokens(c.text) <= 1200  # assignment upper bound
        for c in chunks[:-1]:
            assert estimate_tokens(c.text) >= 500  # no tiny non-final chunks
