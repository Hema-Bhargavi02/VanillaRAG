"""
rag/store/vector_store.py — Persistent vector index (numpy, exact cosine search).

Why numpy and not FAISS/Chroma: a few hundred documents give roughly 10^4 chunks. An exact
dot product over a 10^4 x 768 float32 matrix takes about a millisecond, has no
approximation error, needs no extra service, and keeps the baseline transparent. The same
interface could be backed by FAISS if the corpus grows by orders of magnitude.

On disk (index/):
- embeddings.npy : float32 [n_chunks, dim], L2-normalised
- chunks.jsonl   : one Chunk per line (text + citation metadata), row-aligned with embeddings
- manifest.json  : embedding model, dim, chunking params, counts. Used to refuse a
                   mismatched query model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rag.ingestion.models import Chunk


class VectorStore:
    def __init__(self, embeddings: np.ndarray, chunks: list[Chunk], manifest: dict | None = None):
        if len(embeddings) != len(chunks):
            raise ValueError("embeddings and chunks must be row-aligned")
        self.embeddings = embeddings.astype(np.float32)
        self.chunks = chunks
        self.manifest = manifest or {}

    def __len__(self) -> int:
        return len(self.chunks)

    # ---------- search ----------
    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if len(self.chunks) == 0:
            return []
        scores = self.embeddings @ query_vec.astype(np.float32)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.chunks[i], float(scores[i])) for i in top]

    # ---------- persistence ----------
    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "embeddings.npy", self.embeddings)
        with open(index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        (index_dir / "manifest.json").write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: Path) -> "VectorStore":
        if not (index_dir / "embeddings.npy").exists():
            raise FileNotFoundError(f"No index at {index_dir}. Run `python -m rag ingest` first.")
        embeddings = np.load(index_dir / "embeddings.npy")
        with open(index_dir / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        manifest_path = index_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        return cls(embeddings, chunks, manifest)
