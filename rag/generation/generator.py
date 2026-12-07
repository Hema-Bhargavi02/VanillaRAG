"""
rag/generation/generator.py — Calls Gemini 3.1 Flash Lite to produce a grounded answer.

- Temperature 0 for reproducible, extractive answers.
- JSON-constrained output (response_json_schema) -> {answerable, answer, citations[]}.
- Also exposes `generate_json` for the LLM-as-judge evaluation prompts.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from google.genai import types

from rag.config import settings
from rag.gemini_client import get_client, with_retry
from rag.generation.prompts import ANSWER_SCHEMA, SYSTEM_PROMPT, build_user_prompt
from rag.retrieval import Retrieved

log = logging.getLogger(__name__)


@dataclass
class LLMAnswer:
    answerable: bool
    answer: str
    citations: list[dict] = field(default_factory=list)
    raw: str = ""


def _parse_json(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise


class Generator:
    def __init__(self, model: str | None = None):
        self.model = model or settings.llm_model

    def answer(self, question: str, retrieved: list[Retrieved]) -> LLMAnswer:
        client = get_client()
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=settings.temperature,
            response_mime_type="application/json",
            response_json_schema=ANSWER_SCHEMA,
        )
        resp = with_retry(lambda: client.models.generate_content(
            model=self.model, contents=build_user_prompt(question, retrieved), config=config))
        raw = resp.text or ""
        try:
            data = _parse_json(raw)
        except Exception:
            log.warning("Could not parse model JSON; treating as unanswerable. Raw: %.200s", raw)
            return LLMAnswer(False, "", [], raw)
        return LLMAnswer(
            answerable=bool(data.get("answerable")),
            answer=str(data.get("answer") or "").strip(),
            citations=list(data.get("citations") or []),
            raw=raw,
        )

    def generate_json(self, prompt: str) -> dict:
        """Single-shot JSON generation (used by LLM-as-judge metrics)."""
        client = get_client()
        config = types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json")
        resp = with_retry(lambda: client.models.generate_content(model=self.model, contents=prompt, config=config))
        try:
            return _parse_json(resp.text or "{}")
        except Exception:
            return {}
