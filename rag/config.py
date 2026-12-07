"""
rag/config.py — Central configuration.

Loads settings from `.env` (API key, model ids) and holds every tunable knob of the
pipeline in one place so the choices are explicit and documented:

- Chunking: 300 words (~400 tokens) with 60-word (20%) overlap. Policy clauses are
  usually 1-3 paragraphs; 300 words keeps a clause plus its context in one chunk while
  staying specific enough for precise retrieval. 20% overlap stops a sentence that
  straddles a boundary from being lost to both neighbours.
- Embeddings: gemini-embedding-2 at 768 dims (Matryoshka-truncated, re-normalised).
  768 keeps ~all retrieval quality at 1/4 the storage of 3072.
- k = 6: enough recall for multi-clause questions, small enough to keep the prompt focused.
- MIN_RELEVANCE: if the best cosine score is below this, we abstain without calling the LLM.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    # --- secrets / models ---
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: _env("GEMINI_LLM_MODEL", "gemini-3.1-flash-lite"))
    embed_model: str = field(default_factory=lambda: _env("GEMINI_EMBED_MODEL", "gemini-embedding-2"))
    embed_dim: int = field(default_factory=lambda: int(_env("EMBED_DIM", "768")))

    # --- chunking ---
    chunk_size_words: int = field(default_factory=lambda: int(_env("CHUNK_SIZE_WORDS", "300")))
    chunk_overlap_words: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP_WORDS", "60")))
    min_chunk_words: int = 25  # tiny trailing fragments are merged into the previous chunk

    # --- retrieval / generation ---
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "6")))
    min_relevance: float = field(default_factory=lambda: float(_env("MIN_RELEVANCE", "0.45")))
    temperature: float = 0.0  # deterministic, extractive-style answers

    # --- paths ---
    corpus_dir: Path = PROJECT_ROOT / "data" / "corpus"
    questions_dir: Path = PROJECT_ROOT / "data" / "questions"
    index_dir: Path = PROJECT_ROOT / "index"
    outputs_dir: Path = PROJECT_ROOT / "outputs"

    def require_api_key(self) -> str:
        if not self.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is empty. Put your key in the .env file at the project root."
            )
        return self.gemini_api_key


settings = Settings()
