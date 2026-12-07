"""
rag/gemini_client.py — Shared Gemini SDK client + retry helper.

One lazily-created `google.genai.Client` (API key from .env) used by both the embedder
and the generator. `with_retry` wraps any API call with exponential backoff on per-minute
rate limits (429) and transient server errors (5xx). A per-DAY quota error is not retried,
because waiting minutes cannot fix it; it is raised as a clear RuntimeError instead.
"""

from __future__ import annotations

import logging
import random
import time
from functools import lru_cache
from typing import Callable, TypeVar

from google import genai
from google.genai import errors

from rag.config import settings

log = logging.getLogger(__name__)
T = TypeVar("T")

_RETRYABLE = {408, 429, 500, 502, 503, 504}


@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    return genai.Client(api_key=settings.require_api_key())


def _is_daily_quota(exc: Exception) -> bool:
    text = str(exc).lower()
    return "per day" in text or "perday" in text


def with_retry(fn: Callable[[], T], max_attempts: int = 7, base_delay: float = 2.0) -> T:
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except errors.APIError as exc:
            code = getattr(exc, "code", None)
            if code == 429 and _is_daily_quota(exc):
                raise RuntimeError(
                    "Gemini free-tier DAILY quota is used up. Chunks embedded so far are saved, "
                    "so indexing resumes where it stopped when you retry after the quota resets "
                    "(midnight Pacific), or once billing is enabled on the Google AI project."
                ) from exc
            if code not in _RETRYABLE or attempt == max_attempts:
                raise
            delay = min(60.0, base_delay * 2 ** (attempt - 1)) + random.uniform(0, 1)
            log.warning("Gemini API %s (attempt %d/%d) - retrying in %.1fs", code, attempt, max_attempts, delay)
            time.sleep(delay)
    raise RuntimeError("unreachable")
