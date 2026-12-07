"""
rag/ingestion/pdf_parser.py — Structural PDF parser (PyMuPDF).

Instead of dumping a PDF as one flat string, this recovers the document's structure so
chunks never mix unrelated sections and every chunk knows its heading path and pages:

1. Font statistics  : the most common (char-weighted) font size = body text size.
2. Header/footer    : lines in the top/bottom margin that repeat on many pages
                      (page numbers, running titles, classification banners) are dropped.
3. Tables           : detected with `page.find_tables()`, emitted as Markdown tables, and
                      the overlapping text blocks are skipped so content isn't duplicated.
4. Headings         : a line is a heading if it is larger than body text, or is short and
                      fully bold, or matches clause numbering ("4.2.1 Title", "Annex B",
                      "SECTION 3"). Level = font-size rank, or numbering depth.
5. Sections         : a heading stack is maintained; body paragraphs are attached to the
                      current heading path along with the pages they span.
6. Clean-up         : de-hyphenation across line breaks and whitespace normalisation.

If the PDF has an embedded outline (bookmarks) it is used to sanity-check the title only;
the font heuristic is more robust across mixed-quality government PDFs.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from rag.ingestion.models import Document, Section

# "4", "4.2", "4.2.1" followed by a title; also "Annex A", "Appendix 2", "Section 3", "Part II"
_NUMBERED_HEADING = re.compile(
    r"^(?:(?P<num>\d+(?:\.\d+){0,4})\.?\s+\S"
    r"|(?:annex|appendix|section|part|chapter|schedule)\s+[\w\dIVX]+\b)",
    re.IGNORECASE,
)
_DIGITS = re.compile(r"\d+")
_MARGIN_FRAC = 0.08          # top/bottom 8% of page treated as header/footer zone
_REPEAT_FRAC = 0.5           # repeated on >=50% of pages -> boilerplate
_MAX_HEADING_WORDS = 14


@dataclass
class _Line:
    text: str
    size: float
    bold: bool
    page: int                # 1-based
    y0: float
    y1: float
    page_height: float
    block_no: int


def _iter_lines(page: pymupdf.Page, page_no: int, skip_rects: list[pymupdf.Rect]) -> list[_Line]:
    """Extract visual lines with font size / boldness, skipping text inside tables."""
    lines: list[_Line] = []
    data = page.get_text("dict", sort=True)
    for b_idx, block in enumerate(data.get("blocks", [])):
        if block.get("type") != 0:          # 0 = text, 1 = image
            continue
        brect = pymupdf.Rect(block["bbox"])
        if any(brect.intersects(r) and (brect & r).get_area() > 0.5 * brect.get_area() for r in skip_rects):
            continue
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in spans).strip()
            n_chars = sum(len(s["text"].strip()) for s in spans) or 1
            size = sum(s["size"] * len(s["text"].strip()) for s in spans) / n_chars
            bold = all((s.get("flags", 0) & 16) or "bold" in s.get("font", "").lower() for s in spans)
            x0, y0, x1, y1 = line["bbox"]
            lines.append(_Line(text, round(size, 1), bold, page_no, y0, y1, page.rect.height, b_idx))
    return lines


def _table_to_markdown(table) -> str:
    rows = table.extract() or []
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows if any(c for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def _boilerplate_keys(lines: list[_Line], n_pages: int) -> set[str]:
    """Lines in the header/footer zone that repeat across pages (digits normalised)."""
    if n_pages < 3:
        return set()
    counter: Counter[str] = Counter()
    for ln in lines:
        in_margin = ln.y1 < ln.page_height * _MARGIN_FRAC or ln.y0 > ln.page_height * (1 - _MARGIN_FRAC)
        if in_margin:
            counter[_DIGITS.sub("#", ln.text.lower())] += 1
    return {k for k, c in counter.items() if c >= max(2, _REPEAT_FRAC * n_pages)}


def _is_page_number(text: str) -> bool:
    return bool(re.fullmatch(r"(page\s*)?\d+(\s*(of|/)\s*\d+)?", text.strip(), re.IGNORECASE))


def _clean(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # de-hyphenate across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_pdf(path: Path) -> Document:
    """Parse a PDF into a Document of heading-scoped Sections."""
    doc = pymupdf.open(path)
    n_pages = doc.page_count

    # Pass 1: collect lines + tables page by page
    all_lines: list[_Line] = []
    tables_by_page: dict[int, list[tuple[float, str]]] = {}
    for i, page in enumerate(doc):
        page_no = i + 1
        table_rects: list[pymupdf.Rect] = []
        try:
            # use_layout=False: the layout model adds ~1 s per page; the line/text finder is enough here
            for t in page.find_tables(use_layout=False).tables:
                md = _table_to_markdown(t)
                if md:
                    table_rects.append(pymupdf.Rect(t.bbox))
                    tables_by_page.setdefault(page_no, []).append((t.bbox[1], md))
        except Exception:  # table detection is best-effort
            pass
        all_lines.extend(_iter_lines(page, page_no, table_rects))

    if not all_lines and not tables_by_page:
        # Scanned / image-only PDF: nothing extractable without OCR.
        return Document(doc_id=path.stem, source=path.name, title=path.stem, sections=[])

    # Pass 2: font statistics & boilerplate
    size_counter: Counter[float] = Counter()
    for ln in all_lines:
        size_counter[ln.size] += len(ln.text)
    body_size = size_counter.most_common(1)[0][0] if size_counter else 10.0
    boiler = _boilerplate_keys(all_lines, n_pages)

    heading_sizes = sorted({ln.size for ln in all_lines if ln.size >= body_size * 1.15}, reverse=True)
    size_level = {s: i + 1 for i, s in enumerate(heading_sizes[:4])}

    def heading_level(ln: _Line) -> int | None:
        text = ln.text
        words = len(text.split())
        if words == 0 or words > _MAX_HEADING_WORDS or text.endswith((".", ",", ";", ":")) and words > 6:
            return None
        if not re.search(r"[A-Za-z]", text):
            return None
        m = _NUMBERED_HEADING.match(text)
        if ln.size in size_level:
            return size_level[ln.size]
        if m and (ln.bold or text.isupper()):
            num = m.group("num")
            return min(4, num.count(".") + 1) if num else 1
        if ln.bold and (text.isupper() or text.istitle() or words <= 8) and ln.size >= body_size * 0.95:
            return len(size_level) + 1 if size_level else 2
        return None

    # Pass 3: walk lines, build sections
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []        # (level, heading text)
    paras: list[tuple[str, int]] = []        # finished paragraphs of the current section
    cur: list[str] = []                      # lines of the paragraph being built
    cur_page: list[int] = [0]
    title: str | None = None

    def close_para():
        if cur:
            text = _clean("\n".join(cur)).replace("\n", " ")
            if text:
                paras.append((text, cur_page[0]))
            cur.clear()

    def flush():
        close_para()
        if paras:
            pages = [p for _, p in paras]
            sections.append(Section(
                heading_path=[h for _, h in stack],
                text="\n\n".join(t for t, _ in paras),
                page_start=min(pages), page_end=max(pages),
                paragraphs=list(paras),
            ))
        paras.clear()

    def emit_tables(up_to_page: int, up_to_y: float | None = None):
        for p in sorted(list(tables_by_page)):
            if p > up_to_page:
                break
            remaining = []
            for y, md in tables_by_page[p]:
                if p < up_to_page or up_to_y is None or y <= up_to_y:
                    close_para()
                    paras.append((md, p))        # tables stay intact, newlines preserved
                else:
                    remaining.append((y, md))
            if remaining:
                tables_by_page[p] = remaining
            else:
                del tables_by_page[p]

    prev: _Line | None = None
    for ln in all_lines:
        if _DIGITS.sub("#", ln.text.lower()) in boiler or _is_page_number(ln.text):
            continue
        emit_tables(ln.page, ln.y0)          # keep tables in reading order
        level = heading_level(ln)
        if level is not None:
            # merge multi-line headings (same block, same style, consecutive)
            if prev is not None and prev.block_no == ln.block_no and prev.page == ln.page \
                    and stack and heading_level(prev) == level and not cur and not paras:
                stack[-1] = (level, stack[-1][1] + " " + ln.text)
            else:
                flush()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, ln.text))
                if title is None and ln.page <= 2:
                    title = ln.text
        else:
            # paragraph break when moving to a new block or page
            if prev is not None and (prev.block_no != ln.block_no or prev.page != ln.page):
                close_para()
            if not cur:
                cur_page[0] = ln.page
            cur.append(ln.text)
        prev = ln
    emit_tables(n_pages + 1)
    flush()

    meta_title = (doc.metadata or {}).get("title") or ""
    if len(meta_title.strip()) > 3 and not meta_title.lower().startswith(("microsoft", "untitled")):
        title = meta_title.strip()
    doc.close()
    return Document(doc_id=path.stem, source=path.name, title=title or path.stem, sections=sections)
