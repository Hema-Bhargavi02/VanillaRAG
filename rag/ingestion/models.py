"""
rag/ingestion/models.py — Data classes shared across the pipeline.

- Section: one logical unit of a document (text under a heading), with its heading path
  (e.g. ["4 Award Procedures", "4.2 Single-source justification"]) and page span.
- Document: a parsed source file = id + title + ordered sections.
- Chunk: a retrievable passage cut from a section; carries everything needed to cite it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Section:
    heading_path: list[str]
    text: str
    page_start: int | None = None
    page_end: int | None = None
    # (paragraph_text, page) pairs in reading order; lets the chunker give each chunk
    # its exact page span. Empty for non-paged sources (txt/csv).
    paragraphs: list[tuple[str, int | None]] = field(default_factory=list)

    @property
    def heading(self) -> str:
        return " > ".join(self.heading_path)


@dataclass
class Document:
    doc_id: str          # stable id, e.g. file stem
    source: str          # file name / original reference used in citations
    title: str
    sections: list[Section] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(s.text for s in self.sections)


@dataclass
class Chunk:
    chunk_id: str        # "<doc_id>::c<n>"
    doc_id: str
    source: str
    title: str
    section: str         # heading path joined with " > "
    page_start: int | None
    page_end: int | None
    text: str            # raw passage text (what the LLM quotes from)

    def embedding_text(self) -> str:
        """Text sent to the embedder: structural context + passage.

        Prefixing title and section path makes a chunk like "the threshold is £10,000"
        retrievable for "what is the single-tender threshold?" even when the passage
        itself never repeats the topic words.
        """
        header = f"Document: {self.title}"
        if self.section:
            header += f"\nSection: {self.section}"
        return f"{header}\n\n{self.text}"

    def citation_label(self) -> str:
        """Human-readable citation, e.g. 'policy.pdf, §4.2 Single source, p.12-13'."""
        parts = [self.source]
        if self.section:
            parts.append(f"§ {self.section}")
        if self.page_start is not None:
            if self.page_end is not None and self.page_end != self.page_start:
                parts.append(f"p.{self.page_start}-{self.page_end}")
            else:
                parts.append(f"p.{self.page_start}")
        return ", ".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)
