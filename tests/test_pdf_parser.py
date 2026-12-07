"""
tests/test_pdf_parser.py — Tests for structural PDF parsing: heading hierarchy,
header/footer removal, page tracking and title detection.
"""

from rag.ingestion.loader import parse_text
from rag.ingestion.pdf_parser import parse_pdf


def test_headings_and_hierarchy(sample_pdf):
    doc = parse_pdf(sample_pdf)
    headings = [s.heading for s in doc.sections]
    assert any(h.endswith("1 Introduction") for h in headings)
    # 2.1 nests under 2
    assert any("2 Thresholds > 2.1 Single-source threshold" in h for h in headings)
    # 3 is a sibling of 2, not nested under it
    rec = [h for h in headings if h.endswith("3 Records Management")]
    assert rec and "2 Thresholds" not in rec[0]


def test_title_detected(sample_pdf):
    assert parse_pdf(sample_pdf).title == "Defence Procurement Policy"


def test_boilerplate_removed(sample_pdf):
    text = parse_pdf(sample_pdf).full_text
    assert "OFFICIAL - Defence Procurement Policy" not in text
    assert "Page 2" not in text


def test_pages_tracked(sample_pdf):
    doc = parse_pdf(sample_pdf)
    single = next(s for s in doc.sections if "2.1" in s.heading)
    assert "10,000" in single.text
    assert single.page_start == 1
    # body on page 2 has no new heading, so it continues the 2.1 section
    assert single.page_end == 2
    rec = next(s for s in doc.sections if "Records" in s.heading)
    assert rec.page_start == 3 and all(p == 3 for _, p in rec.paragraphs)


def test_parse_text_markdown():
    doc = parse_text("# Policy\nintro\n## Scope\nApplies to all.\n## Thresholds\n£10k", "d", "d.md")
    assert [s.heading for s in doc.sections] == ["Policy", "Policy > Scope", "Policy > Thresholds"]
