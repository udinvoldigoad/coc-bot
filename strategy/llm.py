"""Client LLM lewat 9Router (OpenAI-compatible).

Provider/model TIDAK di-hardcode: base_url, api key, dan nama model/combo dari env
(LLM_BASE_URL, LLM_API_KEY, LLM_MODEL). Fallback antar model diurus combo 9Router;
di sini retry SDK dimatikan (max_retries=0) supaya batas waktu tetap terkendali.
"""

from __future__ import annotations

import os
from typing import Callable

from . import config

# (messages, timeout_detik) -> teks jawaban
LLMCall = Callable[[list[dict], float], str]


class LLMConfigError(RuntimeError):
    """Env LLM belum lengkap."""


def load_env() -> None:
    """Baca .env (repo utama, lalu lokal) tanpa menimpa env yang sudah ada."""
    from dotenv import load_dotenv

    for path in config.ENV_FILES:
        if path.is_file():
            load_dotenv(path, override=False)


def make_openai_llm() -> LLMCall:
    load_env()
    base_url = os.environ.get(config.ENV_BASE_URL, "").strip()
    api_key = os.environ.get(config.ENV_API_KEY, "").strip()
    model = os.environ.get(config.ENV_MODEL, "").strip()
    missing = [n for n, v in ((config.ENV_BASE_URL, base_url), (config.ENV_API_KEY, api_key), (config.ENV_MODEL, model)) if not v]
    if missing:
        raise LLMConfigError(f"env belum diisi: {', '.join(missing)}")

    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=config.LLM_TOTAL_TIMEOUT_S)

    def call(messages: list[dict], timeout: float) -> str:
        resp = client.with_options(timeout=timeout).chat.completions.create(
            model=model,
            messages=messages,  # type: ignore[arg-type]
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )
        if not resp.choices:
            return ""
        return resp.choices[0].message.content or ""

    return call
