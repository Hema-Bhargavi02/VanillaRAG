"""
tests/test_chunker.py — Tests for the overlapping, section-aware chunker: size limits,
overlap between consecutive chunks, no cross-section chunks, page spans, full coverage.
"""

import pytest

from rag.chunking import chunk_document
from rag.ingestion.models import Document, Section


def _sentences(n, prefix="S"):
    return " ".join(f"{prefix}{i} alpha beta gamma delta epsilon zeta eta theta iota." for i in range(n))


def _doc():
    paras = [(_sentences(5, f"P{p}x"), p // 3 + 1) for p in range(12)]   # 12 paras x 50 words
    return Document("d1", "d1.pdf", "Doc", [
        Section(["A"], "\n\n".join(t for t, _ in paras), 1, 4, paras),
        Section(["B"], "Short section text only.", 5, 5, [("Short section text only.", 5)]),
    ])


def test_size_and_overlap():
    chunks = chunk_document(_doc(), chunk_size=120, overlap=40, min_words=5)
    a = [c for c in chunks if c.section == "A"]
    assert len(a) > 1
    for c in a:
        assert len(c.text.split()) <= 120
    for prev, nxt in zip(a, a[1:]):
        prev_paras, next_paras = prev.text.split("\n\n"), nxt.text.split("\n\n")
        assert next_paras[0] in prev_paras           # sentence/paragraph-aligned overlap
        overlap_words = sum(len(p.split()) for p in next_paras if p in prev_paras)
        assert overlap_words >= 40


def test_no_cross_section_and_full_coverage():
    doc = _doc()
    chunks = chunk_document(doc, chunk_size=120, overlap=40, min_words=5)
    assert {c.section for c in chunks} == {"A", "B"}
    covered = set()
    for c in chunks:
        if c.section == "A":
            covered.update(c.text.split("\n\n"))
    assert covered == {t for t, _ in doc.sections[0].paragraphs}


def test_page_span_and_ids():
    chunks = chunk_document(_doc(), chunk_size=120, overlap=40, min_words=5)
    assert chunks[0].page_start == 1
    assert chunks[-1].page_start == chunks[-1].page_end == 5
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert "Doc" in chunks[0].embedding_text() and "Section: A" in chunks[0].embedding_text()


def test_long_sentence_hard_split():
    long = " ".join(f"w{i}" for i in range(500))
    doc = Document("d", "d.txt", "D", [Section(["X"], long, None, None, [(long, None)])])
    chunks = chunk_document(doc, chunk_size=100, overlap=20, min_words=5)
    assert all(len(c.text.split()) <= 100 for c in chunks)
    assert "w499" in chunks[-1].text


def test_overlap_must_be_smaller():
    with pytest.raises(ValueError):
        chunk_document(_doc(), chunk_size=50, overlap=50)


def test_end_to_end_on_pdf(sample_pdf):
    from rag.ingestion.pdf_parser import parse_pdf
    chunks = chunk_document(parse_pdf(sample_pdf), chunk_size=60, overlap=15)
    hit = [c for c in chunks if "10,000" in c.text]
    assert hit and "2.1" in hit[0].section and hit[0].page_start == 1
