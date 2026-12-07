"""
tests/conftest.py — Shared pytest fixtures: builds a small structured PDF on the fly
(title, numbered headings in larger/bold fonts, a repeated running header, page numbers,
body text spanning two pages) to exercise the structural parser without real data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BODY = ("Contracting authorities must record the justification for every award decision. "
        "The record shall be retained for at least six years after contract expiry. ")


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    doc = pymupdf.open()
    for page_no in range(1, 4):
        page = doc.new_page()
        page.insert_text((72, 30), "OFFICIAL - Defence Procurement Policy", fontsize=8)   # running header
        page.insert_text((300, 820), f"Page {page_no}", fontsize=8)                        # footer
        y = 90
        if page_no == 1:
            page.insert_text((72, y), "Defence Procurement Policy", fontsize=20, fontname="hebo"); y += 40
            page.insert_text((72, y), "1 Introduction", fontsize=14, fontname="hebo"); y += 24
            page.insert_textbox(pymupdf.Rect(72, y, 520, y + 120), BODY * 3, fontsize=10); y += 140
            page.insert_text((72, y), "2 Thresholds", fontsize=14, fontname="hebo"); y += 24
            page.insert_text((72, y), "2.1 Single-source threshold", fontsize=12, fontname="hebo"); y += 20
            page.insert_textbox(pymupdf.Rect(72, y, 520, y + 80),
                                "Single-source awards above GBP 10,000 require written approval "
                                "from the Head of Commercial.", fontsize=10)
        elif page_no == 2:
            page.insert_textbox(pymupdf.Rect(72, y, 520, y + 300), BODY * 6, fontsize=10)
        else:
            page.insert_text((72, y), "3 Records Management", fontsize=14, fontname="hebo"); y += 24
            page.insert_textbox(pymupdf.Rect(72, y, 520, y + 120), BODY * 2, fontsize=10)
    path = tmp_path / "policy_test.pdf"
    doc.save(path)
    doc.close()
    return path
