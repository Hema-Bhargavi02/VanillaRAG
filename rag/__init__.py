"""
rag/__init__.py — Package root for the plain-vanilla RAG system.

Pipeline: ingestion (structural PDF parsing) -> chunking (overlapping, section-aware)
-> embedding (Gemini Embedding 2) -> vector store (numpy cosine) -> retrieval (top-k)
-> generation (Gemini 3.1 Flash Lite, grounded + cited) -> evaluation.
"""

__version__ = "0.1.0"
