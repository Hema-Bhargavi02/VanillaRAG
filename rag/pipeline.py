"""
rag/pipeline.py — End-to-end orchestration.

- `build_index()` : load corpus -> structural parse -> overlapping chunks -> embed -> save index.
- `add_files()`   : parse + chunk + embed only the given files and merge them into the index
  (used by the Streamlit UI; a file with the same name replaces its old chunks).
- `RAGPipeline.ask()` : retrieve top-k -> abstain early if nothing is relevant -> LLM answer
  -> resolve & verify citations -> `RAGAnswer` (answer text + reference list + diagnostics).

Unanswerable handling uses two layers:
1. Retrieval gate: if the best chunk's cosine score < MIN_RELEVANCE, the corpus almost
   certainly lacks the topic, so we abstain without calling the LLM (no chance to guess).
2. LLM gate: the model returns answerable=false when the passages don't contain the answer.
   An "answerable" response with zero valid citations is also downgraded to not-found,
   because an uncited answer is by definition not grounded.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from rag.chunking import chunk_documents
from rag.config import settings
from rag.embedding import embed_documents
from rag.generation import Citation, Generator, resolve_citations
from rag.generation.prompts import NOT_FOUND_MESSAGE
from rag.ingestion import load_corpus
from rag.ingestion.loader import parse_text
from rag.ingestion.pdf_parser import parse_pdf
from rag.retrieval import Retrieved, Retriever
from rag.store import VectorStore

log = logging.getLogger(__name__)


def build_index(corpus_dir=None, index_dir=None) -> VectorStore:
    corpus_dir = corpus_dir or settings.corpus_dir
    index_dir = index_dir or settings.index_dir
    docs = load_corpus(corpus_dir)
    if not docs:
        raise RuntimeError(f"No parsable documents found in {corpus_dir}")
    chunks = chunk_documents(docs)
    log.info("Parsed %d documents into %d chunks", len(docs), len(chunks))
    vectors = embed_documents([c.embedding_text() for c in chunks])
    manifest = {
        "embed_model": settings.embed_model,
        "embed_dim": settings.embed_dim,
        "chunk_size_words": settings.chunk_size_words,
        "chunk_overlap_words": settings.chunk_overlap_words,
        "n_documents": len(docs),
        "n_sections": sum(len(d.sections) for d in docs),
        "n_chunks": len(chunks),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    store = VectorStore(vectors, chunks, manifest)
    store.save(index_dir)
    return store


def _noop(msg: str) -> None:
    pass


def add_files(paths: list[Path], index_dir=None, progress=_noop) -> tuple[VectorStore, dict[str, int]]:
    """Add PDF/TXT/MD files to the index, creating it if needed.

    `progress` receives a short status line at each step (used by the Streamlit UI).
    Returns the updated store and {file name: chunk count}; a count of 0 means no text
    could be extracted (e.g. a scanned PDF), and that file leaves the index unchanged.
    """
    index_dir = index_dir or settings.index_dir
    store = None
    if (index_dir / "embeddings.npy").exists():
        store = VectorStore.load(index_dir)
        Retriever(store)  # refuses to mix embedding models/dimensions

    docs, added = [], {}
    for i, path in enumerate(paths, start=1):
        progress(f"Parsing {path.name} ({i}/{len(paths)})...")
        if path.suffix.lower() == ".pdf":
            doc = parse_pdf(path)
        else:
            doc = parse_text(path.read_text(encoding="utf-8", errors="ignore"), path.stem, path.name)
        added[path.name] = 0
        if doc.sections:
            docs.append(doc)

    replaced = {d.source for d in docs}
    keep = [i for i, c in enumerate(store.chunks) if c.source not in replaced] if store else []
    used_ids = {store.chunks[i].doc_id for i in keep} if store else set()
    for doc in docs:
        if doc.doc_id in used_ids:          # e.g. policy.pdf and policy.txt
            doc.doc_id = doc.source
        used_ids.add(doc.doc_id)

    progress("Chunking...")
    chunks = chunk_documents(docs)
    if not chunks:
        if store is None:
            raise RuntimeError("No text could be extracted (scanned PDFs need OCR).")
        return store, added
    for c in chunks:
        added[c.source] += 1

    progress(f"Embedding {len(chunks)} chunks (this can take a few minutes on the free tier)...")
    vectors = embed_documents([c.embedding_text() for c in chunks], show_progress=False)
    progress("Saving index...")
    if keep:
        vectors = np.vstack([store.embeddings[keep], vectors])
        chunks = [store.chunks[i] for i in keep] + chunks
    manifest = {
        "embed_model": settings.embed_model,
        "embed_dim": settings.embed_dim,
        "chunk_size_words": settings.chunk_size_words,
        "chunk_overlap_words": settings.chunk_overlap_words,
        "n_documents": len({c.source for c in chunks}),
        "n_chunks": len(chunks),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    new_store = VectorStore(vectors, chunks, manifest)
    new_store.save(index_dir)
    return new_store, added


@dataclass
class RAGAnswer:
    question: str
    answer: str
    answerable: bool
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)   # rank, chunk_id, doc_id, score
    abstain_reason: str | None = None                      # "low_relevance" | "llm" | "no_citations"
    invalid_citations: list[int] = field(default_factory=list)
    latency_s: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["citations"] = [c.to_dict() for c in self.citations]
        return d

    def render(self) -> str:
        """Answer text followed by a numbered reference list."""
        lines = [self.answer]
        if self.citations:
            lines.append("\nSources:")
            for c in self.citations:
                check = "" if c.quote_verified else "  (quote not verified)"
                lines.append(f"  [{c.number}] {c.label}{check}")
                if c.quote:
                    lines.append(f'       "{c.quote}"')
        return "\n".join(lines)


class RAGPipeline:
    def __init__(self, store: VectorStore | None = None, k: int | None = None,
                 min_relevance: float | None = None):
        self.store = store or VectorStore.load(settings.index_dir)
        self.retriever = Retriever(self.store, k=k)
        self.generator = Generator()
        self.min_relevance = settings.min_relevance if min_relevance is None else min_relevance

    def ask(self, question: str) -> RAGAnswer:
        t0 = time.perf_counter()
        retrieved: list[Retrieved] = self.retriever.retrieve(question)
        hits = [{"rank": r.rank, "chunk_id": r.chunk.chunk_id, "doc_id": r.chunk.doc_id,
                 "source": r.chunk.source, "score": round(r.score, 4)} for r in retrieved]

        def not_found(reason: str, invalid=None) -> RAGAnswer:
            return RAGAnswer(question, NOT_FOUND_MESSAGE, False, [], hits, reason, invalid or [],
                             time.perf_counter() - t0)

        if not retrieved or retrieved[0].score < self.min_relevance:
            return not_found("low_relevance")

        llm = self.generator.answer(question, retrieved)
        if not llm.answerable or not llm.answer:
            return not_found("llm")

        answer, citations, invalid = resolve_citations(llm.answer, llm.citations, retrieved)
        if invalid:
            log.warning("Model cited non-existent passages %s; they were removed", invalid)
        if not citations:
            return not_found("no_citations", invalid)

        return RAGAnswer(question, answer, True, citations, hits, None, invalid, time.perf_counter() - t0)
