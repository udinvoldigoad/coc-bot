"""LLMStrategy: implementasi `core.contracts.Strategy`.

Alur: prompt -> LLM -> parse/validasi -> (retry 1x kalau invalid) -> BattlePlan.
Fallback rule-based kalau env kosong, request gagal, timeout, atau JSON tetap invalid.
Seluruh percobaan dibatasi satu deadline (config.LLM_TOTAL_TIMEOUT_S).
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Callable

from core.contracts import ArmySlot, BaseAnalysis, BattlePlan

from . import config
from .geometry import usable_spawn_points
from .llm import LLMCall, make_openai_llm
from .parse import PlanError, parse_plan
from .prompt import build_messages, retry_message
from .rules import rule_based_plan

log = logging.getLogger(__name__)

# Thread terpisah supaya deadline tetap keras walau client HTTP macet.
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="strategy-llm")


class LLMStrategy:
    """Strategy berbasis LLM dengan fallback rule-based.

    `llm`: callable (messages, timeout_s) -> teks. None = client 9Router dari env,
    dibuat saat pertama dipakai (test tidak butuh .env).
    """

    def __init__(
        self,
        llm: LLMCall | None = None,
        total_timeout_s: float = config.LLM_TOTAL_TIMEOUT_S,
        retries: int = config.LLM_RETRIES_ON_INVALID,
        llm_factory: Callable[[], LLMCall] = make_openai_llm,
    ) -> None:
        self._llm = llm
        self._factory = llm_factory
        self.total_timeout_s = total_timeout_s
        self.retries = retries
        self.last_fallback_reason: str | None = None

    def plan_attack(self, base: BaseAnalysis, army: list[ArmySlot]) -> BattlePlan:
        self.last_fallback_reason = None
        try:
            return self._plan_llm(base, army)
        except _Fallback as fb:
            self.last_fallback_reason = str(fb)
            log.warning("fallback rule-based: %s", fb)
            return rule_based_plan(base, army, reason=str(fb))

    # ---------- internal ----------

    def _get_llm(self) -> LLMCall:
        if self._llm is None:
            try:
                self._llm = self._factory()
            except Exception as e:  # LLMConfigError, import error, dll
                raise _Fallback(f"client LLM tidak bisa dibuat: {e}") from e
        return self._llm

    def _plan_llm(self, base: BaseAnalysis, army: list[ArmySlot]) -> BattlePlan:
        deadline = time.monotonic() + self.total_timeout_s
        llm = self._get_llm()
        spawns = usable_spawn_points(base, army)
        if not spawns:
            raise _Fallback("tidak ada spawn point yang bisa dipakai")
        messages = build_messages(base, army, spawns)

        last_err: PlanError | None = None
        for attempt in range(self.retries + 1):
            remaining = deadline - time.monotonic()
            if remaining < config.LLM_MIN_ATTEMPT_S:
                raise _Fallback(f"timeout {self.total_timeout_s:g}s habis (percobaan {attempt + 1})"
                                + (f", error terakhir: {last_err}" if last_err else ""))
            text = self._call(llm, messages, remaining)
            try:
                parsed = parse_plan(text, base, army, spawns)
            except PlanError as e:
                last_err = e
                log.info("jawaban LLM invalid (percobaan %d): %s", attempt + 1, e)
                messages = messages + [{"role": "assistant", "content": text}, retry_message(e.errors)]
                continue
            return BattlePlan(parsed.actions, reasoning=parsed.reasoning or "LLM")
        raise _Fallback(f"JSON tetap invalid setelah {self.retries} retry: {last_err}")

    def _call(self, llm: LLMCall, messages: list[dict], remaining: float) -> str:
        fut = _POOL.submit(llm, messages, remaining)
        try:
            return fut.result(timeout=remaining)
        except FutureTimeout as e:
            fut.cancel()
            raise _Fallback(f"timeout {self.total_timeout_s:g}s") from e
        except Exception as e:
            if _is_timeout(e):
                raise _Fallback(f"timeout request: {e}") from e
            raise _Fallback(f"request LLM gagal: {type(e).__name__}: {e}") from e


class _Fallback(Exception):
    """Alasan pindah ke rule-based."""


def _is_timeout(e: BaseException) -> bool:
    return isinstance(e, TimeoutError) or "timeout" in type(e).__name__.lower()
