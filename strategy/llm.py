"""Client LLM lewat 9Router (OpenAI-compatible).

Provider/model TIDAK di-hardcode: base_url, api key, dan nama model/combo dari env
(LLM_BASE_URL, LLM_API_KEY, LLM_MODEL). Fallback antar model diurus combo 9Router;
di sini retry SDK dimatikan (max_retries=0) supaya batas waktu tetap terkendali.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Callable, Union

from . import config

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None


# (messages, timeout_detik) -> jawaban. Boleh str biasa (mis. LLM palsu di test).
LLMCall = Callable[[list[dict], float], Union[str, LLMResponse]]


class LLMConfigError(RuntimeError):
    """Env LLM belum lengkap."""


def load_env() -> None:
    """Baca .env (repo utama, lalu lokal) tanpa menimpa env yang sudah ada."""
    from dotenv import load_dotenv

    for path in config.ENV_FILES:
        if path.is_file():
            load_dotenv(path, override=False)


def resolve_timeout() -> float:
    """Timeout total: env LLM_TIMEOUT_S kalau valid (> 0), selain itu config.LLM_TOTAL_TIMEOUT_S."""
    load_env()
    raw = os.environ.get(config.ENV_TIMEOUT, "").strip()
    if not raw:
        return config.LLM_TOTAL_TIMEOUT_S
    try:
        value = float(raw)
    except ValueError:
        value = 0.0
    if value <= 0:
        log.warning("%s=%r tidak valid, pakai default %gs", config.ENV_TIMEOUT, raw, config.LLM_TOTAL_TIMEOUT_S)
        return config.LLM_TOTAL_TIMEOUT_S
    return value


def make_openai_llm(timeout_s: float = config.LLM_TOTAL_TIMEOUT_S) -> LLMCall:
    """Buat client 9Router. `timeout_s` = timeout default client (per request di-override sisa deadline)."""
    load_env()
    base_url = os.environ.get(config.ENV_BASE_URL, "").strip()
    api_key = os.environ.get(config.ENV_API_KEY, "").strip()
    model = os.environ.get(config.ENV_MODEL, "").strip()
    missing = [n for n, v in ((config.ENV_BASE_URL, base_url), (config.ENV_API_KEY, api_key), (config.ENV_MODEL, model)) if not v]
    if missing:
        raise LLMConfigError(f"env belum diisi: {', '.join(missing)}")

    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=timeout_s)
    effort = os.environ.get(config.ENV_REASONING_EFFORT, "").strip()
    extra = {"reasoning_effort": effort} if effort else {}

    def call(messages: list[dict], timeout: float) -> LLMResponse:
        resp = client.with_options(timeout=min(timeout, timeout_s)).chat.completions.create(
            model=model,
            messages=messages,  # type: ignore[arg-type]
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
            **extra,
        )
        text = (resp.choices[0].message.content or "") if resp.choices else ""
        if resp.choices and getattr(resp.choices[0], "finish_reason", None) == "length":
            log.warning("jawaban LLM terpotong max_tokens=%d (finish_reason=length)", config.LLM_MAX_TOKENS)
        usage = resp.usage
        return LLMResponse(
            text,
            usage.prompt_tokens if usage else None,
            usage.completion_tokens if usage else None,
        )

    return call
