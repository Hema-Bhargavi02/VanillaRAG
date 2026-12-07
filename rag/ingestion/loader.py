"""
rag/ingestion/loader.py — Corpus loader: walks the corpus directory and dispatches each
file to the right parser, returning a list of structured `Document`s.

Supported inputs (the Kaggle corpus format may vary, so we accept the common ones):
- .pdf            -> structural parser (rag/ingestion/pdf_parser.py)
- .md / .txt      -> Markdown-style heading parser ('#' headings or numbered clause lines)
- .csv / .jsonl / .json -> one document per row/record; the text column and id column are
                     auto-detected (e.g. 'text'/'content'/'body' and 'doc_id'/'id'/'filename').
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from rag.ingestion.models import Document, Section
from rag.ingestion.pdf_parser import parse_pdf

log = logging.getLogger(__name__)

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_NUM_HEADING = re.compile(r"^(\d+(?:\.\d+){0,3})\.?\s+([A-Z][^.]{2,100})$")
TEXT_COLS = ("text", "content", "body", "document", "doc_text", "page_content", "full_text")
ID_COLS = ("doc_id", "document_id", "id", "filename", "file_name", "source", "name")
TITLE_COLS = ("title", "doc_title", "name", "filename")


def parse_text(text: str, doc_id: str, source: str, title: str | None = None) -> Document:
    """Split plain text / markdown into sections on '#' headings or numbered clause lines."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section([h for _, h in stack], body))
        buf.clear()

    for line in text.splitlines():
        s = line.strip()
        m = _MD_HEADING.match(s)
        n = _NUM_HEADING.match(s) if not m else None
        if m or n:
            level = len(m.group(1)) if m else n.group(1).count(".") + 1
            heading = m.group(2).strip() if m else s
            flush()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            if title is None:
                title = heading
        else:
            buf.append(line)
    flush()
    return Document(doc_id=doc_id, source=source, title=title or doc_id, sections=sections)


def _pick(cols: list[str], candidates: tuple[str, ...]) -> str | None:
    lower = {c.lower(): c for c in cols}
    return next((lower[c] for c in candidates if c in lower), None)


def _load_table(path: Path) -> list[Document]:
    if path.suffix == ".csv":
        df = pd.read_csv(path)
    elif path.suffix == ".jsonl":
        df = pd.read_json(path, lines=True)
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))
        df = pd.DataFrame(raw if isinstance(raw, list) else raw.get("documents", raw.get("data", [])))
    text_col = _pick(list(df.columns), TEXT_COLS)
    if text_col is None:
        log.warning("Skipping %s: no text column among %s", path.name, list(df.columns))
        return []
    id_col = _pick(list(df.columns), ID_COLS)
    title_col = _pick(list(df.columns), TITLE_COLS)
    docs = []
    for i, row in df.iterrows():
        doc_id = str(row[id_col]) if id_col else f"{path.stem}_{i}"
        title = str(row[title_col]) if title_col and pd.notna(row[title_col]) else None
        docs.append(parse_text(str(row[text_col]), doc_id=doc_id, source=doc_id, title=title))
    return docs


def load_corpus(corpus_dir: Path) -> list[Document]:
    """Load every supported file under `corpus_dir` (recursively)."""
    files = sorted(p for p in corpus_dir.rglob("*") if p.is_file() and not p.name.startswith("."))
    docs: list[Document] = []
    for path in tqdm(files, desc="Parsing corpus"):
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                docs.append(parse_pdf(path))
            elif suffix in (".md", ".txt"):
                docs.append(parse_text(path.read_text(encoding="utf-8", errors="ignore"),
                                       doc_id=path.stem, source=path.name))
            elif suffix in (".csv", ".jsonl", ".json"):
                docs.extend(_load_table(path))
        except Exception as exc:  # one bad file must not kill the whole ingest
            log.warning("Failed to parse %s: %s", path.name, exc)

    empty = [d.source for d in docs if not d.sections]
    if empty:
        log.warning("%d document(s) yielded no text (scanned PDFs need OCR): %s", len(empty), empty[:10])

    # doc_ids must be unique because they prefix chunk ids
    seen: dict[str, int] = {}
    for d in docs:
        if d.doc_id in seen:
            seen[d.doc_id] += 1
            d.doc_id = f"{d.doc_id}__{seen[d.doc_id]}"
        else:
            seen[d.doc_id] = 0
    return [d for d in docs if d.sections]
