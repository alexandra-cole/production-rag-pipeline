"""Thin wrapper around the OpenAI client with strict timeouts.

Every LLM call in this project goes through here so that timeouts and retries are
configured in exactly one place. If no API key is configured the helpers return
``None`` and callers fall back to deterministic, offline logic.
"""

from __future__ import annotations

import logging
from typing import Any

from src.config import Settings

log = logging.getLogger(__name__)


def get_openai_client(settings: Settings) -> Any | None:
    if not settings.openai_api_key:
        return None
    try:
        from openai import OpenAI
    except ImportError:  # pragma: no cover - dependency is declared
        log.warning("openai package not installed; running without an LLM")
        return None
    # max_retries=1 keeps worst-case latency bounded: timeout * 2.
    return OpenAI(api_key=settings.openai_api_key, timeout=settings.llm_timeout_s, max_retries=1)


def chat_complete(
    client: Any,
    model: str,
    messages: list[dict[str, str]],
    *,
    timeout: float,
    json_mode: bool = False,
    max_tokens: int = 500,
) -> str:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "timeout": timeout,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    return (resp.choices[0].message.content or "").strip()
