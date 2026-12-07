"""
rag/ingestion/__init__.py — Ingestion package: turns raw corpus files into structured
`Document` objects (title + ordered sections with heading paths and page ranges).
"""

from rag.ingestion.models import Document, Section
from rag.ingestion.loader import load_corpus

__all__ = ["Document", "Section", "load_corpus"]
