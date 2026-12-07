"""
rag/chunking/__init__.py — Chunking package: section-aware sliding-window chunker with overlap.
"""

from rag.chunking.chunker import chunk_document, chunk_documents

__all__ = ["chunk_document", "chunk_documents"]
