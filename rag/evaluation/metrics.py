"""
rag/evaluation/metrics.py — Metric functions (pure and unit-testable).

Retrieval quality (needs gold source docs):
- hit_at_k        : did ANY gold document appear in the top-k? (can the LLM possibly answer?)
- recall_at_k     : fraction of gold documents retrieved (multi-document questions)
- mrr             : 1/rank of the first gold document (is the right doc near the top?)

Answer quality (needs gold answers):
- token_f1        : SQuAD-style token overlap F1; cheap, deterministic, but wording-sensitive
- LLM judge       : correct / partial / incorrect (in evaluate.py), robust to paraphrase

Grounding / citation correctness (label-free, runs on every answer):
- citation_validity : share of the model's citations that point to passages it was actually given
- quote_support     : share of citations whose verbatim quote is found in the cited chunk
- citation_doc_precision (needs gold sources): share of cited docs that are gold docs

Unanswerable handling (needs answerable labels):
- abstention precision / recall / F1 for the "not in corpus" class, and false-answer rate
  (answered when it should have abstained, which is the most harmful failure).
"""

from __future__ import annotations

import re
import string
from collections import Counter
from pathlib import PurePath

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_CITE = re.compile(r"\[\d+\]")


def normalize_doc(name: str) -> str:
    """Compare documents by bare stem: 'Policy_v2.pdf' == 'policy_v2' == 'docs/Policy_v2.PDF'."""
    stem = PurePath(str(name).strip().replace("\\", "/")).name
    stem = re.sub(r"\.(pdf|txt|md|docx?|html?)$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"__\d+$", "", stem)            # de-dup suffix added by the loader
    return stem.lower()


def doc_matches(retrieved_doc: str, gold_doc: str) -> bool:
    return normalize_doc(retrieved_doc) == normalize_doc(gold_doc)


def first_gold_rank(retrieved_docs: list[str], gold_docs: list[str]) -> int | None:
    for rank, d in enumerate(retrieved_docs, start=1):
        if any(doc_matches(d, g) for g in gold_docs):
            return rank
    return None


def hit_at_k(retrieved_docs: list[str], gold_docs: list[str]) -> float:
    return 1.0 if first_gold_rank(retrieved_docs, gold_docs) is not None else 0.0


def recall_at_k(retrieved_docs: list[str], gold_docs: list[str]) -> float:
    if not gold_docs:
        return 0.0
    found = sum(any(doc_matches(d, g) for d in retrieved_docs) for g in gold_docs)
    return found / len(gold_docs)


def reciprocal_rank(retrieved_docs: list[str], gold_docs: list[str]) -> float:
    r = first_gold_rank(retrieved_docs, gold_docs)
    return 1.0 / r if r else 0.0


def _tokens(text: str) -> list[str]:
    text = _CITE.sub(" ", text.lower())
    text = "".join(ch for ch in text if ch not in set(string.punctuation) - {"%", "£", "$", "€"})
    return _ARTICLES.sub(" ", text).split()


def token_f1(prediction: str, reference: str) -> float:
    p, r = _tokens(prediction), _tokens(reference)
    if not p or not r:
        return float(p == r)
    common = Counter(p) & Counter(r)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(r)
    return 2 * precision * recall / (precision + recall)


def citation_doc_precision(cited_docs: list[str], gold_docs: list[str]) -> float | None:
    if not cited_docs or not gold_docs:
        return None
    return sum(any(doc_matches(c, g) for g in gold_docs) for c in cited_docs) / len(cited_docs)


def abstention_scores(pred_abstain: list[bool], gold_unanswerable: list[bool]) -> dict:
    tp = sum(p and g for p, g in zip(pred_abstain, gold_unanswerable))
    fp = sum(p and not g for p, g in zip(pred_abstain, gold_unanswerable))
    fn = sum((not p) and g for p, g in zip(pred_abstain, gold_unanswerable))
    n_unans = sum(gold_unanswerable)
    n_ans = len(gold_unanswerable) - n_unans
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if n_unans else None)
    return {
        "n_unanswerable": n_unans,
        "abstain_precision": precision,
        "abstain_recall": recall,
        "abstain_f1": f1,
        "false_answer_rate": (fn / n_unans) if n_unans else None,    # answered an unanswerable q
        "false_abstain_rate": (fp / n_ans) if n_ans else None,       # refused an answerable q
    }


def mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None
