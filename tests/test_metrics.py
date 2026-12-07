"""
tests/test_metrics.py — Tests for evaluation metrics (retrieval, answer F1, abstention)
and the question-file loader's column auto-detection.
"""

import pandas as pd

from rag.evaluation import metrics as M
from rag.evaluation.questions import load_questions


def test_doc_normalisation():
    assert M.doc_matches("data/Policy_V2.PDF", "policy_v2")


def test_retrieval_metrics():
    ranked = ["a.pdf", "b.pdf", "c.pdf"]
    assert M.hit_at_k(ranked, ["c"]) == 1.0
    assert M.reciprocal_rank(ranked, ["b", "c"]) == 0.5
    assert M.recall_at_k(ranked, ["c", "z"]) == 0.5
    assert M.hit_at_k(ranked, ["z"]) == 0.0


def test_token_f1():
    assert M.token_f1("The threshold is £10,000 [1].", "threshold is £10,000") == 1.0
    assert M.token_f1("nothing", "something else") == 0.0


def test_abstention():
    s = M.abstention_scores([True, False, True, False], [True, True, False, False])
    assert s["abstain_precision"] == 0.5 and s["abstain_recall"] == 0.5
    assert s["false_answer_rate"] == 0.5 and s["false_abstain_rate"] == 0.5


def test_load_questions_autodetect(tmp_path):
    p = tmp_path / "q.csv"
    pd.DataFrame({
        "ID": [1, 2],
        "Question": ["What is the threshold?", "Who is the CEO of Mars?"],
        "Expected_Answer": ["£10,000", "Not in the corpus"],
        "Source_Docs": ["policy.pdf; annex.pdf", ""],
    }).to_csv(p, index=False)
    qs = load_questions(p)
    assert qs[0].gold_sources == ["policy.pdf", "annex.pdf"] and qs[0].answerable is True
    assert qs[1].answerable is False
