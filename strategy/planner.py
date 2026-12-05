"""LLMStrategy: implementasi `core.contracts.Strategy`.

Alur: prompt -> LLM -> parse/validasi + repair -> (retry 1x hanya kalau JSON rusak atau
tidak ada deploy valid) -> BattlePlan. Action invalid dibuang (repair), bukan memicu retry;
jumlah/alasannya di `LLMStrategy.last_repairs`.
Fallback rule-based kalau env kosong, request gagal, timeout, atau JSON tetap invalid.
Seluruh percobaan dibatasi satu deadline (env LLM_TIMEOUT_S, default config.LLM_TOTAL_TIMEOUT_S).
Action "end" di akhir plan = executor berhenti mengirim aksi, BUKAN tombol Akhiri Serangan.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Callable

from core.contracts import ArmySlot, BaseAnalysis, BattlePlan

from . import config
from .geometry import usable_spawn_points
from .llm import LLMCall, LLMResponse, make_openai_llm, resolve_timeout
from .memory import safe_recall
from .parse import PlanError, parse_plan
from .prompt import build_messages, retry_message
from .rules import rule_based_plan

log = logging.getLogger(__name__)

# Thread terpisah supaya deadline tetap keras walau client HTTP macet.
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="strategy-llm")


class LLMStrategy:
    """Strategy berbasis LLM dengan fallback rule-based.

    `llm`: callable (messages, timeout_s) -> str | LLMResponse. None = client 9Router
    dari env, dibuat saat pertama dipakai (test tidak butuh .env).
    `total_timeout_s`: batas waktu semua percobaan. None = env LLM_TIMEOUT_S, atau
    config.LLM_TOTAL_TIMEOUT_S. Nilai yang sama dipakai sebagai timeout client OpenAI.
    `llm_factory`: (timeout_s) -> LLMCall, dipanggil kalau `llm` None.
    `memory`: opsional `strategy.memory.StrategyMemory` (atau objek apa pun dengan
    `recall_for_prompt`). Konteks memori + playbook pro ditempel ke prompt sistem; error
    memori tidak pernah menggagalkan perencanaan. None = perilaku lama persis sama.

    Plan selalu diakhiri Action "end". Artinya: executor berhenti mengirim aksi
    (timeline selesai). BUKAN perintah menekan tombol Akhiri Serangan; battle
    tetap berjalan sampai selesai sendiri.
    """

    def __init__(
        self,
        llm: LLMCall | None = None,
        total_timeout_s: float | None = None,
        retries: int = config.LLM_RETRIES_ON_INVALID,
        llm_factory: Callable[[float], LLMCall] = make_openai_llm,
        memory: Any = None,
    ) -> None:
        self._llm = llm
        self._factory = llm_factory
        self.total_timeout_s = total_timeout_s if total_timeout_s is not None else resolve_timeout()
        self.retries = retries
        self.last_fallback_reason: str | None = None
        # Alasan tiap action LLM yang dibuang saat repair (plan terakhir). Kosong = tidak ada.
        self.last_repairs: list[str] = []
        self.memory = memory
        # Blok memori yang terakhir dikirim ke LLM ("" = tanpa memori).
        self.last_memory_context: str = ""

    def plan_attack(self, base: BaseAnalysis, army: list[ArmySlot]) -> BattlePlan:
        self.last_fallback_reason = None
        self.last_repairs = []
        self.last_memory_context = ""
        t0 = time.monotonic()
        try:
            plan = self._plan_llm(base, army)
        except _Fallback as fb:
            self.last_fallback_reason = str(fb)
            log.warning("fallback rule-based: %s", fb)
            plan = rule_based_plan(base, army, reason=str(fb))
        log.info("plan_attack selesai %.2fs (%d action, fallback=%s, repair=%d dibuang)",
                 time.monotonic() - t0, len(plan.actions), self.last_fallback_reason is not None,
                 len(self.last_repairs))
        return plan

    # ---------- internal ----------

    def _get_llm(self) -> LLMCall:
        if self._llm is None:
            try:
                self._llm = self._factory(self.total_timeout_s)
            except Exception as e:  # LLMConfigError, import error, dll
                raise _Fallback(f"client LLM tidak bisa dibuat: {e}") from e
        return self._llm

    def _plan_llm(self, base: BaseAnalysis, army: list[ArmySlot]) -> BattlePlan:
        deadline = time.monotonic() + self.total_timeout_s
        llm = self._get_llm()
        spawns = usable_spawn_points(base, army)
        if not spawns:
            raise _Fallback("tidak ada spawn point yang bisa dipakai")
        self.last_memory_context = safe_recall(self.memory, "home", base, army) if self.memory is not None else ""
        messages = build_messages(base, army, spawns, memory_context=self.last_memory_context)

        last_err: PlanError | None = None
        for attempt in range(1, self.retries + 2):
            remaining = deadline - time.monotonic()
            if remaining < config.LLM_MIN_ATTEMPT_S:
                raise _Fallback(f"timeout {self.total_timeout_s:g}s habis (percobaan {attempt})"
                                + (f", error terakhir: {last_err}" if last_err else ""))
            resp, elapsed = self._call(llm, messages, remaining, attempt)
            try:
                parsed = parse_plan(resp.text, base, army, spawns)
            except PlanError as e:
                last_err = e
                _log_attempt(attempt, elapsed, resp, f"invalid: {e}")
                # Jawaban kosong: jangan kirim pesan assistant kosong (sebagian provider
                # OpenAI-compatible menolaknya dengan HTTP 400); cukup pesan retry.
                prev = [{"role": "assistant", "content": resp.text}] if resp.text.strip() else []
                messages = messages + prev + [retry_message(e.errors)]
                continue
            self.last_repairs = list(parsed.dropped)
            _log_attempt(attempt, elapsed, resp,
                         f"valid, {len(parsed.dropped)} action dibuang" if parsed.dropped else "valid")
            return BattlePlan(parsed.actions, reasoning=parsed.reasoning or "LLM")
        raise _Fallback(f"JSON tetap invalid setelah {self.retries} retry: {last_err}")

    def _call(self, llm: LLMCall, messages: list[dict], remaining: float, attempt: int) -> tuple[LLMResponse, float]:
        t0 = time.monotonic()
        fut = _POOL.submit(llm, messages, remaining)
        try:
            out = fut.result(timeout=remaining)
        except FutureTimeout as e:
            fut.cancel()
            log.info("LLM percobaan %d: %.2fs, timeout", attempt, time.monotonic() - t0)
            raise _Fallback(f"timeout {self.total_timeout_s:g}s") from e
        except Exception as e:
            log.info("LLM percobaan %d: %.2fs, gagal: %s", attempt, time.monotonic() - t0, type(e).__name__)
            if _is_timeout(e):
                raise _Fallback(f"timeout request: {e}") from e
            raise _Fallback(f"request LLM gagal: {type(e).__name__}: {e}") from e
        resp = out if isinstance(out, LLMResponse) else LLMResponse(str(out))
        return resp, time.monotonic() - t0


def _log_attempt(attempt: int, elapsed: float, resp: LLMResponse, status: str) -> None:
    log.info("LLM percobaan %d: %.2fs, token in=%s out=%s, %s",
             attempt, elapsed, resp.input_tokens, resp.output_tokens, status)


class _Fallback(Exception):
    """Alasan pindah ke rule-based."""


def _is_timeout(e: BaseException) -> bool:
    return isinstance(e, TimeoutError) or "timeout" in type(e).__name__.lower()
