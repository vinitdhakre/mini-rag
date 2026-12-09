"""Section-aware, sentence-packed chunker with character-accurate overlap.

Tokens are *estimated* as ``chars / 4`` (the usual rule of thumb for English).
That avoids shipping a tokenizer (tiktoken downloads vocab files at runtime,
which breaks on locked-down hosts) and is accurate enough for sizing chunks.

Algorithm
---------
1. Find markdown headings; every line of text is tagged with its section title.
2. Cut the text into sentence/line "units" (spans of the original string, so
   formatting such as bullet lists survives untouched).
3. Greedily pack units into a chunk until adding one more would exceed the
   target size.
4. Start the next chunk with trailing units of the previous one that fit in the
   overlap budget, so facts straddling a boundary appear in both chunks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

CHARS_PER_TOKEN = 4

_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
# sentence end followed by a capital/digit/quote, a blank line, or a list item
_SEP_RE = re.compile(
    r"(?<=[.!?])[ \t]+(?=[A-Z0-9\"'(\[])"
    r"|\n[ \t]*\n"
    r"|\n(?=[ \t]*(?:[-*•]|\d+[.)])[ \t])"
)


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)


@dataclass
class Chunk:
    text: str
    source: str
    title: str
    section: str  # section contributing the most text (used as the citation label)
    sections: list[str] = field(default_factory=list)  # all sections it touches
    position: int = 0  # 0-based index within the document
    char_start: int = 0
    char_end: int = 0

    @property
    def token_estimate(self) -> int:
        return estimate_tokens(self.text)


@dataclass
class _Unit:
    start: int
    end: int
    section: str


def _sections(text: str, default_title: str) -> list[tuple[str, int, int]]:
    """Return [(section_title, start, end)] covering the whole text."""
    marks: list[tuple[int, str]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        m = _HEADING_RE.match(line.rstrip("\r\n"))
        if m:
            marks.append((offset, m.group(2).strip()))
        offset += len(line)
    if not marks or marks[0][0] > 0:
        marks.insert(0, (0, default_title))
    out = []
    for i, (start, title) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        if text[start:end].strip():
            out.append((title, start, end))
    return out


def _hard_split(text: str, start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    """Split an oversized span at whitespace (or mid-word if there is none)."""
    spans = []
    while end - start > max_chars:
        cut = text.rfind(" ", start + max_chars // 2, start + max_chars)
        cut = cut + 1 if cut != -1 else start + max_chars
        spans.append((start, cut))
        start = cut
    spans.append((start, end))
    return spans


def _units(text: str, section: str, start: int, end: int, max_chars: int) -> list[_Unit]:
    units: list[_Unit] = []
    pos = start
    body = text[start:end]
    cuts = [(start + m.start(), start + m.end()) for m in _SEP_RE.finditer(body)]
    bounds = []
    for cut_start, cut_end in cuts:
        bounds.append((pos, cut_start))
        pos = cut_end
    bounds.append((pos, end))
    for s, e in bounds:
        # trim whitespace but keep offsets accurate
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if s >= e:
            continue
        for hs, he in _hard_split(text, s, e, max_chars):
            units.append(_Unit(hs, he, section))
    return units


def chunk_text(
    text: str,
    source: str,
    title: str | None = None,
    target_tokens: int = 1000,
    overlap_pct: float = 0.12,
) -> list[Chunk]:
    if not 0 <= overlap_pct < 0.5:
        raise ValueError("overlap_pct must be in [0, 0.5)")
    if target_tokens < 50:
        raise ValueError("target_tokens must be >= 50")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        return []

    max_chars = target_tokens * CHARS_PER_TOKEN
    overlap_chars = int(max_chars * overlap_pct)

    doc_title = title
    if not doc_title:
        for line in text.splitlines():
            m = _HEADING_RE.match(line)
            if m and len(m.group(1)) == 1:
                doc_title = m.group(2).strip()
                break
    doc_title = doc_title or source

    units: list[_Unit] = []
    for sec_title, s, e in _sections(text, doc_title):
        units.extend(_units(text, sec_title, s, e, max_chars))

    chunks: list[Chunk] = []
    cur: list[_Unit] = []
    fresh = 0  # units in `cur` that have not been emitted yet

    def emit() -> None:
        first, last = cur[0], cur[-1]
        secs: list[str] = []
        weight: dict[str, int] = {}
        for u in cur:
            if u.section not in secs:
                secs.append(u.section)
            weight[u.section] = weight.get(u.section, 0) + (u.end - u.start)
        main_section = max(secs, key=lambda s: weight[s])  # ties -> earliest
        chunks.append(
            Chunk(
                text=text[first.start : last.end],
                source=source,
                title=doc_title,
                section=main_section,
                sections=secs,
                position=len(chunks),
                char_start=first.start,
                char_end=last.end,
            )
        )

    for unit in units:
        if cur and unit.end - cur[0].start > max_chars:
            emit()
            tail: list[_Unit] = []
            for u in reversed(cur):
                if cur[-1].end - u.start > overlap_chars:
                    break
                tail.insert(0, u)
            while tail and unit.end - tail[0].start > max_chars:
                tail.pop(0)
            if len(tail) == len(cur):  # never re-emit the same chunk
                tail.pop(0)
            cur, fresh = tail, 0
        cur.append(unit)
        fresh += 1

    if cur and fresh:
        emit()
    return chunks
