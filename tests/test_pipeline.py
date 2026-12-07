"""
tests/test_pipeline.py — Offline tests of the ask() control flow with fake retriever and
generator (no API key needed): low-relevance abstention, LLM abstention, uncited answers
downgraded to "not found", and a normal cited answer.
"""

import numpy as np

from rag.generation.generator import LLMAnswer
from rag.generation.prompts import NOT_FOUND_MESSAGE
from rag.ingestion.models import Chunk
from rag.pipeline import RAGPipeline
from rag.retrieval import Retrieved
from rag.store import VectorStore


class FakeRetriever:
    def __init__(self, score):
        self.k, self.score = 3, score

    def retrieve(self, q, k=None):
        c = Chunk("p::c0", "p", "p.pdf", "Policy", "2 Thresholds", 3, 3, "Awards above £10,000 need approval.")
        return [Retrieved(1, c, self.score)]


class FakeGenerator:
    def __init__(self, out):
        self.out = out

    def answer(self, q, r):
        return self.out


def _pipe(score, out):
    p = RAGPipeline.__new__(RAGPipeline)
    p.store = VectorStore(np.zeros((0, 4)), [])
    p.retriever, p.generator, p.min_relevance = FakeRetriever(score), FakeGenerator(out), 0.45
    return p


def test_low_relevance_abstains_without_llm():
    ans = _pipe(0.2, None).ask("q")
    assert not ans.answerable and ans.abstain_reason == "low_relevance" and ans.answer == NOT_FOUND_MESSAGE


def test_llm_abstains():
    ans = _pipe(0.8, LLMAnswer(False, "", [])).ask("q")
    assert ans.abstain_reason == "llm"


def test_uncited_answer_is_rejected():
    ans = _pipe(0.8, LLMAnswer(True, "It is £10,000.", [])).ask("q")
    assert ans.abstain_reason == "no_citations"


def test_cited_answer():
    out = LLMAnswer(True, "Awards above £10,000 need approval [1].",
                    [{"passage": 1, "quote": "Awards above £10,000 need approval"}])
    ans = _pipe(0.8, out).ask("q")
    assert ans.answerable and ans.citations[0].label == "p.pdf, § 2 Thresholds, p.3"
    assert ans.citations[0].quote_verified
    assert "Sources:" in ans.render()
