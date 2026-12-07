"""
tests/test_citations.py — Tests for citation resolution: renumbering, removal of
hallucinated passage ids, chunk->source mapping and verbatim quote verification.
"""

from rag.generation.citations import quote_in_text, resolve_citations
from rag.ingestion.models import Chunk
from rag.retrieval import Retrieved


def _r(rank, doc, text, page=1):
    c = Chunk(f"{doc}::c{rank}", doc, f"{doc}.pdf", doc.title(), "2 Thresholds", page, page, text)
    return Retrieved(rank, c, 0.8 - rank / 100)


RETRIEVED = [
    _r(1, "alpha", "General guidance on procurement."),
    _r(2, "beta", "Single-source awards above GBP 10,000 require written approval.", page=7),
    _r(3, "gamma", "Records are kept for six years."),
]


def test_renumber_and_map():
    answer = "Approval is needed above GBP 10,000 [2]. Records last six years [3]."
    raw = [{"passage": 2, "quote": "above GBP 10,000 require written approval"},
           {"passage": 3, "quote": "kept for six years"}]
    text, cites, invalid = resolve_citations(answer, raw, RETRIEVED)
    assert text == "Approval is needed above GBP 10,000 [1]. Records last six years [2]."
    assert [c.source for c in cites] == ["beta.pdf", "gamma.pdf"]
    assert cites[0].label == "beta.pdf, § 2 Thresholds, p.7"
    assert all(c.quote_verified for c in cites) and invalid == []


def test_hallucinated_passage_removed():
    text, cites, invalid = resolve_citations("Fact [2][9].", [{"passage": 9, "quote": "x"}], RETRIEVED)
    assert text == "Fact [1]." and invalid == [9] and len(cites) == 1


def test_unverified_quote_flagged():
    _, cites, _ = resolve_citations("X [1].", [{"passage": 1, "quote": "budget is 5 million"}], RETRIEVED)
    assert cites[0].quote_verified is False


def test_quote_normalisation():
    assert quote_in_text("Single-source   awards ABOVE", "single-source awards above GBP")
    assert quote_in_text("procure-\nment", "procurement rules")
