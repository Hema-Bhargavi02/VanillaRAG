"""
rag/generation/citations.py — Citation resolution & verification.

Turns the model's raw output (inline [n] markers + {passage, quote} list) into checked
citations that point back to real documents:

1. Collect cited passage numbers from both the inline [n] markers and the citation list.
2. Drop any number outside 1..k (hallucinated passage ids) and strip those markers from
   the answer text.
3. Map each valid number to its chunk -> source file, section path, page span, chunk id.
4. Verify each supporting quote is actually present in the cited chunk (normalised exact
   match, falling back to >=80% token containment to tolerate whitespace/hyphenation).
5. Renumber citations 1..m in order of first appearance so the final answer reads
   "... [1] ... [2]" with a matching reference list.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from rag.retrieval import Retrieved

_MARKER = re.compile(r"\[(\d+)\]")
_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"[a-z0-9£$€%.]+")


@dataclass
class Citation:
    number: int              # final number shown in the answer
    passage: int             # original retrieval rank [n] given to the LLM
    chunk_id: str
    doc_id: str
    source: str
    section: str
    page_start: int | None
    page_end: int | None
    label: str               # human-readable "file, § section, p.x"
    quote: str
    quote_verified: bool
    score: float             # retrieval similarity of the cited chunk

    def to_dict(self) -> dict:
        return asdict(self)


def _norm(text: str) -> str:
    text = text.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    return _WS.sub(" ", text).strip()


def quote_in_text(quote: str, text: str, min_containment: float = 0.8) -> bool:
    q, t = _norm(quote).strip(" .\"'"), _norm(text)
    if not q:
        return False
    if q in t:
        return True
    q_tokens = _TOKEN.findall(q)
    if not q_tokens:
        return False
    t_tokens = set(_TOKEN.findall(t))
    return sum(tok in t_tokens for tok in q_tokens) / len(q_tokens) >= min_containment


def resolve_citations(answer: str, raw_citations: list[dict], retrieved: list[Retrieved]
                      ) -> tuple[str, list[Citation], list[int]]:
    """Return (renumbered answer, citations, invalid passage numbers the model invented)."""
    by_rank = {r.rank: r for r in retrieved}
    quotes: dict[int, str] = {}
    for item in raw_citations or []:
        try:
            n = int(item.get("passage"))
        except (TypeError, ValueError):
            continue
        quotes.setdefault(n, str(item.get("quote", "")).strip())

    inline = [int(m) for m in _MARKER.findall(answer)]
    order: list[int] = []
    for n in inline + list(quotes):          # first-appearance order, inline markers first
        if n not in order:
            order.append(n)

    invalid = [n for n in order if n not in by_rank]
    valid = [n for n in order if n in by_rank]
    renumber = {old: new for new, old in enumerate(valid, start=1)}

    def _sub(m: re.Match) -> str:
        n = int(m.group(1))
        return f"[{renumber[n]}]" if n in renumber else ""

    clean_answer = _MARKER.sub(_sub, answer)
    clean_answer = re.sub(r"\s+([.,;:])", r"\1", clean_answer).strip()

    citations = []
    for old in valid:
        r = by_rank[old]
        c = r.chunk
        quote = quotes.get(old, "")
        citations.append(Citation(
            number=renumber[old], passage=old, chunk_id=c.chunk_id, doc_id=c.doc_id,
            source=c.source, section=c.section, page_start=c.page_start, page_end=c.page_end,
            label=c.citation_label(), quote=quote,
            quote_verified=bool(quote) and quote_in_text(quote, c.text), score=r.score,
        ))
    return clean_answer, citations, invalid
