"""
rag/generation/prompts.py — Prompt templates for grounded, cited answering.

Design of the answer prompt:
- The model sees ONLY the retrieved chunks, each labelled [1]..[k] with source/section/page.
- Hard rules: use only the context; cite every factual sentence with [n]; never cite a
  number that wasn't provided; if the context does not contain the answer, set
  answerable=false instead of guessing (partial answers must say what is missing).
- For every citation the model must copy a short verbatim supporting quote. We then
  verify the quote exists in that chunk (see citations.py), which is a cheap, mechanical
  grounding check on each answer.
- Output is constrained JSON (response schema), so parsing never depends on free text.
"""

from __future__ import annotations

from rag.retrieval import Retrieved

NOT_FOUND_MESSAGE = "I could not find an answer to this question in the provided documents."

SYSTEM_PROMPT = """You are a precise question-answering assistant for defence procurement and policy documents.
You answer ONLY from the numbered context passages supplied with each question.

Rules:
1. Use only facts stated in the context passages. Do not use outside knowledge, even if you are confident.
2. Every sentence that states a fact must end with one or more citation markers like [1] or [2][4],
   referring to the passage numbers that support it. Only cite passage numbers that exist in the context.
3. If the passages do not contain the information needed to answer, set "answerable" to false and
   leave the answer empty. Do not guess, do not answer from general knowledge.
4. If the passages answer only part of the question, answer that part (with citations) and state
   clearly which part is not covered by the documents.
5. For each passage you cite, give one short supporting quote copied VERBATIM from that passage
   (a phrase or sentence, max ~30 words).
6. Be concise and specific: keep exact figures, thresholds, dates, roles and document names as written."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {
            "type": "boolean",
            "description": "true only if the context passages contain the information needed to answer",
        },
        "answer": {
            "type": "string",
            "description": "The answer with inline [n] citation markers; empty if not answerable",
        },
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "passage": {"type": "integer", "description": "passage number n that was cited"},
                    "quote": {"type": "string", "description": "verbatim supporting text from that passage"},
                },
                "required": ["passage", "quote"],
            },
        },
    },
    "required": ["answerable", "answer", "citations"],
}


def format_context(retrieved: list[Retrieved]) -> str:
    blocks = []
    for r in retrieved:
        c = r.chunk
        header = f"[{r.rank}] Source: {c.source}"
        if c.section:
            header += f" | Section: {c.section}"
        if c.page_start is not None:
            header += f" | Page: {c.page_start}" + (f"-{c.page_end}" if c.page_end != c.page_start else "")
        blocks.append(f"{header}\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def build_user_prompt(question: str, retrieved: list[Retrieved]) -> str:
    return (
        f"Context passages:\n\n{format_context(retrieved)}\n\n"
        f"=====\nQuestion: {question}\n\n"
        "Answer using only the passages above, following the rules."
    )


JUDGE_PROMPT = """You are grading a question-answering system. Be strict and objective.

Question: {question}

Reference answer: {reference}

System answer: {answer}

Is the system answer correct with respect to the reference answer? Minor wording differences are fine;
missing or wrong key facts (numbers, thresholds, names, conditions) are not.
Reply with JSON: {{"verdict": "correct" | "partial" | "incorrect", "reason": "<one sentence>"}}"""

FAITHFULNESS_PROMPT = """You are checking whether an answer is fully supported by the given context.

Context:
{context}

Answer:
{answer}

List each factual claim in the answer and decide whether the context supports it.
Reply with JSON: {{"supported_claims": <int>, "total_claims": <int>, "unsupported": ["<claim>", ...]}}"""
