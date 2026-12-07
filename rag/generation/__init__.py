"""
rag/generation/__init__.py — Generation package: grounded answer generation with citations.
"""

from rag.generation.citations import Citation, resolve_citations
from rag.generation.generator import Generator, LLMAnswer

__all__ = ["Citation", "resolve_citations", "Generator", "LLMAnswer"]
