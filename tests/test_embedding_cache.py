"""
tests/test_embedding_cache.py — Offline test of the resumable embedding cache: a run that
fails midway keeps its finished batches, and the next run only embeds what is missing.
(The embedder is replaced by a fake, so no API key or quota is needed.)
"""

import numpy as np
import pytest

from rag.embedding import embedder


def test_resume_after_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(embedder, "BATCH_SIZE", 2)
    texts = [f"chunk {i}" for i in range(5)]
    calls = []

    def fake_embed(batch, task_type):
        calls.append(list(batch))
        if len(calls) == 2:                        # second batch fails (e.g. daily quota)
            raise RuntimeError("quota")
        return np.array([[1.0, float(len(t))] + [0.0] * 6 for t in batch], dtype=np.float32)

    monkeypatch.setattr(embedder, "_embed", fake_embed)
    with pytest.raises(RuntimeError):
        embedder.embed_documents(texts, show_progress=False, cache_dir=tmp_path)

    # first batch of 2 was saved to the cache before the failure
    def fake_embed_ok(batch, task_type):
        calls.append(list(batch))
        return np.ones((len(batch), 8), dtype=np.float32)

    monkeypatch.setattr(embedder, "_embed", fake_embed_ok)
    out = embedder.embed_documents(texts, show_progress=False, cache_dir=tmp_path)

    assert out.shape == (5, 8)
    assert len(calls) == 2 + 2                    # run 1: 2 calls; run 2 embeds only the 3 missing chunks
    assert sum(len(b) for b in calls[2:]) == 3
    assert all(c not in sum(calls[2:], []) for c in calls[0])
