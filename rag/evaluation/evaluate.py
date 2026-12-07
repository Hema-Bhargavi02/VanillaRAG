"""
rag/evaluation/evaluate.py — Runs the pipeline over a question set and scores it.

Outputs (in outputs/):
- results.jsonl     : full per-question record (answer, citations, retrieved chunks, metrics)
- submission.csv    : id, answer (answer text + compact source list)
- eval_report.json  : aggregate metrics (also printed)

Metrics are computed whenever the labels they need exist (see metrics.py). Label-free
grounding metrics (citation validity, quote support, abstention rate) always run.
`--judge` adds LLM-as-judge correctness (vs gold answers) and claim-level faithfulness
(answer vs retrieved context). It costs one extra LLM call per question per metric.
`--retrieval-only` scores retrieval alone (no generation): a quick, cheap loop for tuning
chunk size and k.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

from tqdm import tqdm

from rag.config import settings
from rag.evaluation import metrics as M
from rag.evaluation.questions import EvalQuestion, load_questions
from rag.generation.prompts import FAITHFULNESS_PROMPT, JUDGE_PROMPT, format_context
from rag.pipeline import RAGPipeline
from rag.retrieval import Retrieved

log = logging.getLogger(__name__)


def _ranked_docs(hits: list[dict]) -> list[str]:
    seen: list[str] = []
    for h in hits:
        if h["source"] not in seen:
            seen.append(h["source"])
    return seen


def _retrieval_metrics(q: EvalQuestion, hits: list[dict]) -> dict:
    if not q.gold_sources or q.answerable is False:
        return {}
    docs = [h["source"] for h in hits] + [h["doc_id"] for h in hits]
    ranked = _ranked_docs(hits)
    ranked_ids = list(dict.fromkeys(h["doc_id"] for h in hits))
    rr = max(M.reciprocal_rank(ranked, q.gold_sources), M.reciprocal_rank(ranked_ids, q.gold_sources))
    return {
        "hit_at_k": M.hit_at_k(docs, q.gold_sources),
        "recall_at_k": M.recall_at_k(docs, q.gold_sources),
        "mrr": rr,
    }


def run_evaluation(questions_path: Path, judge: bool = False, retrieval_only: bool = False,
                   limit: int | None = None, out_dir: Path | None = None) -> dict:
    out_dir = out_dir or settings.outputs_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions(questions_path)[:limit]
    pipe = RAGPipeline()
    k = pipe.retriever.k
    chunk_by_id = {c.chunk_id: c for c in pipe.store.chunks}

    records = []
    for q in tqdm(questions, desc="Evaluating"):
        rec: dict = {"id": q.qid, "question": q.question, "gold_answer": q.gold_answer,
                     "gold_sources": q.gold_sources, "gold_answerable": q.answerable, "type": q.qtype}
        if retrieval_only:
            retrieved: list[Retrieved] = pipe.retriever.retrieve(q.question)
            hits = [{"rank": r.rank, "chunk_id": r.chunk.chunk_id, "doc_id": r.chunk.doc_id,
                     "source": r.chunk.source, "score": round(r.score, 4)} for r in retrieved]
            rec.update(retrieved=hits, **_retrieval_metrics(q, hits))
            records.append(rec)
            continue

        try:
            ans = pipe.ask(q.question)
        except Exception as exc:  # keep the batch going; record the failure
            log.error("Question %s failed: %s", q.qid, exc)
            rec["error"] = str(exc)
            records.append(rec)
            continue

        rec.update(ans.to_dict())
        rec.update(_retrieval_metrics(q, ans.retrieved))
        n_valid, n_invalid = len(ans.citations), len(ans.invalid_citations)
        if ans.answerable:
            rec["citation_validity"] = n_valid / (n_valid + n_invalid) if (n_valid + n_invalid) else None
            rec["quote_support"] = M.mean(float(c.quote_verified) for c in ans.citations)
            rec["citation_doc_precision"] = M.citation_doc_precision(
                [c.source for c in ans.citations], q.gold_sources)
        if q.gold_answer and q.answerable is not False and ans.answerable:
            rec["token_f1"] = round(M.token_f1(ans.answer, q.gold_answer), 4)

        if judge and ans.answerable:
            if q.gold_answer and q.answerable is not False:
                v = pipe.generator.generate_json(JUDGE_PROMPT.format(
                    question=q.question, reference=q.gold_answer, answer=ans.answer))
                rec["judge_verdict"] = v.get("verdict")
                rec["judge_reason"] = v.get("reason")
            ctx = [Retrieved(rank=c.number, chunk=chunk_by_id[c.chunk_id], score=c.score)
                   for c in ans.citations]
            f = pipe.generator.generate_json(FAITHFULNESS_PROMPT.format(
                context=format_context(ctx), answer=ans.answer))
            if f.get("total_claims"):
                rec["faithfulness"] = round(f.get("supported_claims", 0) / f["total_claims"], 4)
                rec["unsupported_claims"] = f.get("unsupported", [])
        records.append(rec)

    report = _aggregate(records, k, retrieval_only)
    _write_outputs(records, report, out_dir, retrieval_only)
    return report


def _aggregate(records: list[dict], k: int, retrieval_only: bool) -> dict:
    ok = [r for r in records if "error" not in r]
    report: dict = {"n_questions": len(records), "n_errors": len(records) - len(ok), "k": k}

    ret = [r for r in ok if "hit_at_k" in r]
    if ret:
        report["retrieval"] = {
            "n_scored": len(ret),
            f"hit@{k}": M.mean(r["hit_at_k"] for r in ret),
            f"recall@{k}": M.mean(r["recall_at_k"] for r in ret),
            "mrr": M.mean(r["mrr"] for r in ret),
        }
    if retrieval_only:
        return report

    answered = [r for r in ok if r.get("answerable")]
    report["grounding"] = {
        "answered_rate": M.mean(float(bool(r.get("answerable"))) for r in ok),
        "citation_validity": M.mean(r.get("citation_validity") for r in answered),
        "quote_support": M.mean(r.get("quote_support") for r in answered),
        "citation_doc_precision": M.mean(r.get("citation_doc_precision") for r in answered),
        "faithfulness_llm": M.mean(r.get("faithfulness") for r in answered),
        "avg_citations_per_answer": M.mean(len(r.get("citations") or []) for r in answered),
    }
    f1s = [r["token_f1"] for r in ok if "token_f1" in r]
    verdicts = [r["judge_verdict"] for r in ok if r.get("judge_verdict")]
    if f1s or verdicts:
        report["answer_quality"] = {
            "token_f1": M.mean(f1s),
            "judge_correct": M.mean(float(v == "correct") for v in verdicts) if verdicts else None,
            "judge_correct_or_partial": M.mean(float(v in ("correct", "partial")) for v in verdicts) if verdicts else None,
        }
    labelled = [r for r in ok if r.get("gold_answerable") is not None]
    if labelled:
        report["unanswerable"] = M.abstention_scores(
            [not r.get("answerable") for r in labelled],
            [r["gold_answerable"] is False for r in labelled],
        )
    report["abstain_reasons"] = {
        reason: sum(r.get("abstain_reason") == reason for r in ok)
        for reason in ("low_relevance", "llm", "no_citations")
    }
    report["avg_latency_s"] = M.mean(r.get("latency_s") for r in ok)
    return report


def _write_outputs(records: list[dict], report: dict, out_dir: Path, retrieval_only: bool) -> None:
    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if retrieval_only:
        return
    with open(out_dir / "submission.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer", "sources"])
        for r in records:
            sources = "; ".join(f"[{c['number']}] {c['label']}" for c in r.get("citations") or [])
            w.writerow([r["id"], r.get("answer", ""), sources])
