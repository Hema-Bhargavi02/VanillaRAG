"""
rag/embedding/embedder.py — Turns text into vectors with Gemini Embedding 2.

Choices:
- Asymmetric task types: chunks are embedded with RETRIEVAL_DOCUMENT and questions with
  RETRIEVAL_QUERY. The model is trained for this pairing; it beats embedding both sides
  the same way for question->passage search.
- 768 output dimensions (Matryoshka truncation). Google only pre-normalises the full 3072-d
  output, so truncated vectors are L2-normalised here; cosine similarity then reduces to
  a dot product in the vector store.
- Batched requests (up to 100 texts per call) with retry/backoff for per-minute limits.
- Resumable cache: every embedded chunk is appended to index/embed_cache.jsonl keyed by a
  hash of its text (and model + dimension). If indexing stops (for example on the free-tier
  daily quota), the next run only embeds the chunks that are still missing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from google.genai import types
from tqdm import tqdm

from rag.config import settings
from rag.gemini_client import get_client, with_retry

BATCH_SIZE = 100
CACHE_NAME = "embed_cache.jsonl"


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


def _embed(texts: list[str], task_type: str) -> np.ndarray:
    """Embed texts and return one row per input text.

    Some Gemini embedding models/endpoints return one vector per input, while others may
    return a single vector for the whole batch. Handle both so indexing doesn't fail.
    """
    client = get_client()
    config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=settings.embed_dim)

    if len(texts) == 1:
        resp = with_retry(lambda: client.models.embed_content(
            model=settings.embed_model, contents=texts, config=config))
        return np.array([e.values for e in resp.embeddings], dtype=np.float32)

    # Try batch first (faster when supported). Fall back to per-text if response count mismatches.
    resp = with_retry(lambda: client.models.embed_content(
        model=settings.embed_model, contents=texts, config=config))
    vectors = np.array([e.values for e in resp.embeddings], dtype=np.float32)
    if len(vectors) == len(texts):
        return vectors

    # Fallback: embed one text at a time (correct for models that don't batch this way).
    rows = []
    for text in texts:
        r = with_retry(lambda t=text: client.models.embed_content(
            model=settings.embed_model, contents=[t], config=config))
        rows.append(np.array(r.embeddings[0].values, dtype=np.float32))
    return np.vstack(rows)


def _key(text: str) -> str:
    raw = f"{settings.embed_model}|{settings.embed_dim}|{text}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _load_cache(path: Path) -> dict[str, np.ndarray]:
    cache: dict[str, np.ndarray] = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    cache[row["k"]] = np.asarray(row["v"], dtype=np.float32)
                except (json.JSONDecodeError, KeyError):
                    continue  # a half-written line from an interrupted run
    return cache


def embed_documents(texts: list[str], show_progress: bool = True,
                    cache_dir: Path | None = None) -> np.ndarray:
    cache_dir = cache_dir or settings.index_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / CACHE_NAME
    cache = _load_cache(cache_path)

    keys = [_key(t) for t in texts]
    missing = list(dict.fromkeys(i for i, k in enumerate(keys) if k not in cache))
    if not texts:
        return np.zeros((0, settings.embed_dim), dtype=np.float32)

    starts = range(0, len(missing), BATCH_SIZE)
    if show_progress and starts:
        starts = tqdm(starts, desc="Embedding chunks", total=len(starts))
    for s in starts:
        idx = missing[s:s + BATCH_SIZE]
        vectors = _embed([texts[i] for i in idx], "RETRIEVAL_DOCUMENT")
        with open(cache_path, "a", encoding="utf-8") as f:   # saved per batch, so progress survives
            for i, v in zip(idx, vectors):
                f.write(json.dumps({"k": keys[i], "v": v.tolist()}) + "\n")
                cache[keys[i]] = v

    return _normalize(np.vstack([cache[k] for k in keys]))


def embed_query(text: str) -> np.ndarray:
    return _normalize(_embed([text], "RETRIEVAL_QUERY"))[0]
