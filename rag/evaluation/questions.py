"""
rag/evaluation/questions.py — Loads a question set (csv / json / jsonl) into `EvalQuestion`s.

Column names are auto-detected so the Kaggle file works without editing code:
- question     : question | query | prompt
- id           : id | qid | question_id
- gold answer  : answer | expected_answer | reference_answer | ground_truth | gold_answer
- gold sources : source | sources | doc_id | document | source_doc | evidence | relevant_docs
                 (string, or a list / ';' / ',' / '|' separated string of file names or ids)
- answerable   : answerable | is_answerable | has_answer (bool/0-1/yes-no). If missing,
                 a gold answer that reads like "not in corpus"/"cannot be answered"/"N/A"
                 is treated as unanswerable.
Any label that is missing simply disables the metrics that need it.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

Q_COLS = ("question", "query", "prompt", "question_text")
ID_COLS = ("id", "qid", "question_id", "query_id")
ANS_COLS = ("answer", "expected_answer", "reference_answer", "ground_truth", "gold_answer", "reference")
SRC_COLS = ("source", "sources", "doc_id", "doc_ids", "document", "documents", "source_doc",
            "source_docs", "source_document", "evidence", "relevant_docs", "gold_docs", "citation", "citations")
ANSWERABLE_COLS = ("answerable", "is_answerable", "has_answer")
TYPE_COLS = ("type", "question_type", "category")

_UNANSWERABLE_HINT = re.compile(
    r"^(n/?a|none|unanswerable|not answerable|no answer)$|not (in|covered by|found in) the (corpus|documents)"
    r"|cannot be answered|insufficient information", re.IGNORECASE)


@dataclass
class EvalQuestion:
    qid: str
    question: str
    gold_answer: str | None = None
    gold_sources: list[str] = field(default_factory=list)
    answerable: bool | None = None
    qtype: str | None = None


def _pick(cols, candidates):
    lower = {str(c).lower().strip(): c for c in cols}
    return next((lower[c] for c in candidates if c in lower), None)


def _split_sources(value) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, (list, tuple)):
        items = value
    else:
        s = str(value).strip()
        if s.startswith("["):
            try:
                items = ast.literal_eval(s)
            except (ValueError, SyntaxError):
                items = re.split(r"[;,|]", s.strip("[]"))
        else:
            items = re.split(r"[;|]" if ";" in s or "|" in s else r",", s)
    return [str(i).strip().strip("'\"") for i in items if str(i).strip()]


def _to_bool(v) -> bool | None:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "y", "t"):
        return True
    if s in ("0", "false", "no", "n", "f"):
        return False
    return None


def load_questions(path: Path) -> list[EvalQuestion]:
    if path.suffix == ".csv":
        df = pd.read_csv(path)
    elif path.suffix == ".jsonl":
        df = pd.read_json(path, lines=True)
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))
        df = pd.DataFrame(raw if isinstance(raw, list) else raw.get("questions", raw.get("data", [])))

    cols = list(df.columns)
    q_col = _pick(cols, Q_COLS)
    if q_col is None:
        raise ValueError(f"No question column found in {path.name}; columns are {cols}")
    id_col, ans_col, src_col = _pick(cols, ID_COLS), _pick(cols, ANS_COLS), _pick(cols, SRC_COLS)
    ansbl_col, type_col = _pick(cols, ANSWERABLE_COLS), _pick(cols, TYPE_COLS)

    out = []
    for i, row in df.iterrows():
        gold = row[ans_col] if ans_col else None
        gold = None if gold is None or (isinstance(gold, float) and pd.isna(gold)) else str(gold)
        answerable = _to_bool(row[ansbl_col]) if ansbl_col else None
        qtype = str(row[type_col]) if type_col and pd.notna(row[type_col]) else None
        if answerable is None and qtype and "unanswer" in qtype.lower():
            answerable = False
        if answerable is None and gold is not None:
            answerable = not bool(_UNANSWERABLE_HINT.search(gold.strip()))
        out.append(EvalQuestion(
            qid=str(row[id_col]) if id_col else str(i),
            question=str(row[q_col]),
            gold_answer=gold,
            gold_sources=_split_sources(row[src_col]) if src_col else [],
            answerable=answerable,
            qtype=qtype,
        ))
    return out
