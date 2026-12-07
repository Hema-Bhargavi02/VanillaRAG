"""
rag/chunking/chunker.py — Section-aware, sentence-aligned sliding-window chunker with overlap.

How a section becomes chunks:
1. The section is split into *units*: paragraphs (each tagged with its page); paragraphs
   longer than the chunk size are split into sentences; a single sentence longer than the
   chunk size is hard-split by words. Markdown tables are kept as single units when they fit.
2. Units are packed greedily into a window of up to `chunk_size` words.
3. The next window starts with the trailing units of the previous one totalling at least
   `overlap` words (sentence-aligned overlap), so a fact that straddles a boundary is fully
   present in at least one chunk and no chunk starts mid-sentence.
4. Chunks never cross section boundaries — a chunk is always about one heading — and a
   tiny trailing chunk (< min_chunk_words) is merged into its predecessor.

Each chunk carries doc id, source file, title, heading path and exact page span for citation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag.config import settings
from rag.ingestion.models import Chunk, Document, Section

_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[\"'(\[]?[A-Z0-9])")


@dataclass
class _Unit:
    text: str
    page: int | None
    words: int


def _n_words(text: str) -> int:
    return len(text.split())


def _section_units(section: Section, chunk_size: int) -> list[_Unit]:
    paragraphs = section.paragraphs or [
        (p, section.page_start) for p in re.split(r"\n\s*\n", section.text) if p.strip()
    ]
    units: list[_Unit] = []
    for para, page in paragraphs:
        para = para.strip()
        if not para:
            continue
        if _n_words(para) <= chunk_size:
            units.append(_Unit(para, page, _n_words(para)))
            continue
        for sent in _SENT_SPLIT.split(para):
            words = sent.split()
            if not words:
                continue
            # hard split a runaway sentence (or table) into chunk-sized slices
            for i in range(0, len(words), chunk_size):
                piece = words[i:i + chunk_size]
                units.append(_Unit(" ".join(piece), page, len(piece)))
    return units


def _windows(units: list[_Unit], chunk_size: int, overlap: int) -> list[list[_Unit]]:
    windows: list[list[_Unit]] = []
    i = 0
    while i < len(units):
        window: list[_Unit] = []
        size = 0
        j = i
        while j < len(units) and (not window or size + units[j].words <= chunk_size):
            window.append(units[j])
            size += units[j].words
            j += 1
        windows.append(window)
        if j >= len(units):
            break
        # step back over trailing units to create the overlap, but always advance by >= 1 unit
        back, k = 0, j
        while k - 1 > i and back < overlap and back + units[k - 1].words < size:
            k -= 1
            back += units[k].words
        i = k
    return windows


def chunk_document(doc: Document, chunk_size: int | None = None, overlap: int | None = None,
                   min_words: int | None = None) -> list[Chunk]:
    chunk_size = chunk_size or settings.chunk_size_words
    overlap = settings.chunk_overlap_words if overlap is None else overlap
    min_words = settings.min_chunk_words if min_words is None else min_words
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    for section in doc.sections:
        windows = _windows(_section_units(section, chunk_size), chunk_size, overlap)
        # merge a tiny tail into the previous window (it is mostly overlap anyway)
        if len(windows) > 1 and sum(u.words for u in windows[-1]) < min_words:
            tail = windows.pop()
            windows[-1].extend(u for u in tail if u not in windows[-1])
        for window in windows:
            pages = [u.page for u in window if u.page is not None]
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}::c{len(chunks)}",
                doc_id=doc.doc_id,
                source=doc.source,
                title=doc.title,
                section=section.heading,
                page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None,
                text="\n\n".join(u.text for u in window),
            ))
    return chunks


def chunk_documents(docs: list[Document], **kwargs) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, **kwargs))
    return out
