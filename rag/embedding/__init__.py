"""
rag/embedding/__init__.py — Embedding package: Gemini Embedding 2 wrapper.
"""

from rag.embedding.embedder import embed_documents, embed_query

__all__ = ["embed_documents", "embed_query"]
