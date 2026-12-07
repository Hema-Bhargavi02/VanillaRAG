"""
rag/retrieval/retriever.py — Dense top-k retriever.

Embeds the question with RETRIEVAL_QUERY, runs exact cosine search, and returns the k best
chunks with scores. It checks that the index was built with the same embedding model and
dimension as the query side. Mixing models would silently return garbage neighbours.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag.config import settings
from rag.embedding import embed_query
from rag.ingestion.models import Chunk
from rag.store import VectorStore


@dataclass
class Retrieved:
    rank: int            # 1-based; also the [n] id shown to the LLM
    chunk: Chunk
    score: float         # cosine similarity in [-1, 1]


class Retriever:
    def __init__(self, store: VectorStore, k: int | None = None):
        self.store = store
        self.k = k or settings.top_k
        m = store.manifest
        if m and (m.get("embed_model") != settings.embed_model or m.get("embed_dim") != settings.embed_dim):
            raise RuntimeError(
                f"Index built with {m.get('embed_model')}@{m.get('embed_dim')}d but config is "
                f"{settings.embed_model}@{settings.embed_dim}d. Re-run `python -m rag ingest`."
            )

    def retrieve(self, question: str, k: int | None = None) -> list[Retrieved]:
        qvec = embed_query(question)
        hits = self.store.search(qvec, k or self.k)
        return [Retrieved(rank=i + 1, chunk=c, score=s) for i, (c, s) in enumerate(hits)]
