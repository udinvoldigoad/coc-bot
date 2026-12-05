"""Executor Builder Base 2.0 (Desa Tukang): deploy, troop active ability & hero recharge.

Fitur khusus Builder Base dibanding Home Village:
- Default WAJIB ``dry_run=True`` (simpan overlay tanpa tap).
- Menyimpan overlay per stage ke ``debug_out / (overlay_name or f"bb_stage{stage}_overlay.png")`` tanpa
  extra ``device.screenshot()`` jika ``frame`` diberikan.
- Mendukung ``deploy``, ``hero_ability`` (re-tap slot untuk active ability troop maupun
  rechargeable hero ability berkali-kali), ``wait``, dan ``end`` (berhenti kirim aksi,
  BUKAN menekan tombol menyerah).
- Early-stop saat menunggu jeda panjang (mis. +15 detik recharge hero): memotong sleep
  ke interval poll ``<= 1.0s`` dan memeriksa ``should_stop_fn()`` agar tidak men-tap
  slot ability ketika layar sudah pindah ke Stage 2 atau layar hasil.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
import math
from pathlib import Path
import time

import cv2

from core.contracts import Action, ArmySlot, BattlePlan, Device, Image, Point
from executor.config import (
    DEBUG_OUT,
    REPEAT_TAP_DELAY_MS,
    SLOT_SELECT_DELAY_MS,
    TAP_MARKER_RADIUS,
)

logger = logging.getLogger(__name__)

BB_EARLY_STOP_POLL_S: float = 1.0
BB_EARLY_STOP_MAX_FAILURES: int = 3


class BBExecutor:
    """Executor timeline battle untuk Builder Base Stage 1 dan Stage 2."""

    def __init__(
        self,
        debug_out: str | Path = DEBUG_OUT,
        *,
        early_stop_poll_s: float = BB_EARLY_STOP_POLL_S,
    ) -> None:
        if not math.isfinite(early_stop_poll_s) or early_stop_poll_s <= 0:
            raise ValueError("early_stop_poll_s must be finite and > 0")
        self.debug_out = Path(debug_out)
        self.early_stop_poll_s = early_stop_poll_s
        self.last_overlay_path: Path | None = None

    def execute(
        self,
        plan: BattlePlan,
        army: list[ArmySlot],
        device: Device,
        dry_run: bool = True,
        *,
        stage: int = 1,
        frame: Image | None = None,
        should_stop_fn: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        overlay_name: str | None = None,
    ) -> int:
        """Jalankan ``BattlePlan`` untuk satu stage Builder Base.

        ``overlay_name``: nama file overlay di ``debug_out`` (default
        ``bb_stage{stage}_overlay.png``); path terakhir disimpan di ``last_overlay_path``.
        Mengembalikan jumlah aksi yang dieksekusi di device (0 pada ``dry_run=True``).
        """
        if stage not in (1, 2):
            raise ValueError(f"Builder Base stage harus 1 atau 2, dapat {stage!r}")

        slots: dict[str, ArmySlot] = {}
        for slot in army:
            slots.setdefault(slot.name, slot)
        self._validate_units(plan, slots)

        self.last_overlay_path = None
        if dry_run or frame is not None:
            self.last_overlay_path = self._write_overlay(
                plan, slots, device, stage=stage, frame=frame, overlay_name=overlay_name)

        if dry_run:
            for action in plan.actions:
                if action.type == "end":
                    logger.info(
                        "BB stage=%d dry run at t=%d ms: end, timeline stops here",
                        stage,
                        action.t_ms,
                    )
                    break
                logger.info(
                    "BB stage=%d dry run at t=%d ms: type=%s unit=%s pos=%s count=%d note=%s",
                    stage,
                    action.t_ms,
                    action.type,
                    action.unit,
                    action.pos,
                    action.count,
                    action.note,
                )
            return 0

        executed = 0
        started_at = clock()
        stop_failures = [0]

        for action in plan.actions:
            if action.type == "end":
                # end = berhenti mengirim aksi; BUKAN menekan tombol Akhiri Serangan.
                logger.info(
                    "BB stage=%d timeline end at t=%d ms: executor stops sending actions",
                    stage,
                    action.t_ms,
                )
                break

            target_time = started_at + action.t_ms / 1000.0
            if self._wait_until(
                target_time,
                should_stop_fn=should_stop_fn,
                clock=clock,
                sleep=sleep,
                _failure_state=stop_failures,
            ):
                logger.info(
                    "BB stage=%d early stop before t=%d ms: type=%s unit=%s note=%s",
                    stage,
                    action.t_ms,
                    action.type,
                    action.unit,
                    action.note,
                )
                break

            if action.type == "wait":
                executed += 1
                logger.info(
                    "BB stage=%d executed action at t=%d ms: type=%s unit=%s pos=%s count=%d note=%s",
                    stage,
                    action.t_ms,
                    action.type,
                    action.unit,
                    action.pos,
                    action.count,
                    action.note,
                )
                continue

            if action.type == "spell":
                logger.warning(
                    "BB stage=%d skipping unsupported spell action at t=%d ms: unit=%s",
                    stage,
                    action.t_ms,
                    action.unit,
                )
                continue

            if action.type in ("deploy", "hero_ability"):
                slot = self._slot_for_action(action, slots)
                if not slot.ready:
                    logger.info(
                        "BB stage=%d skipping action for not-ready slot %s at t=%d ms",
                        stage,
                        slot.name,
                        action.t_ms,
                    )
                    continue

                device.tap(*slot.slot_pos)
                if action.type == "deploy":
                    if SLOT_SELECT_DELAY_MS > 0:
                        sleep(SLOT_SELECT_DELAY_MS / 1000.0)
                    if action.pos is None:
                        raise ValueError(f"deploy action for {slot.name} has no target")
                    for idx in range(action.count):
                        device.tap(*action.pos)
                        if idx + 1 < action.count and REPEAT_TAP_DELAY_MS > 0:
                            sleep(REPEAT_TAP_DELAY_MS / 1000.0)

                executed += 1
                logger.info(
                    "BB stage=%d executed action at t=%d ms: type=%s unit=%s pos=%s count=%d note=%s",
                    stage,
                    action.t_ms,
                    action.type,
                    slot.name,
                    action.pos,
                    action.count,
                    action.note,
                )

        return executed

    def _wait_until(
        self,
        target_time: float,
        *,
        should_stop_fn: Callable[[], bool] | None,
        clock: Callable[[], float],
        sleep: Callable[[float], None],
        _failure_state: list[int] | None = None,
    ) -> bool:
        """Tunggu hingga ``target_time``; potong sleep jika jeda > poll_s & ada ``should_stop_fn``.

        Mengembalikan ``True`` jika berhenti awal karena ``should_stop_fn()`` bernilai True
        atau gagal beruntun ``>= BB_EARLY_STOP_MAX_FAILURES`` kali.
        """
        remaining = target_time - clock()
        if remaining <= 0:
            return False

        poll_s = self.early_stop_poll_s
        if should_stop_fn is None or remaining <= poll_s:
            sleep(remaining)
            return False

        failures = _failure_state if _failure_state is not None else [0]
        last_check_time: float | None = None

        def check_stop() -> bool:
            nonlocal last_check_time
            try:
                stopped = bool(should_stop_fn())
            except Exception as exc:  # noqa: BLE001 - glitch ADB tidak langsung crash siklus
                failures[0] += 1
                last_check_time = clock()
                logger.warning(
                    "BB should_stop_fn gagal (%d/%d): %s",
                    failures[0],
                    BB_EARLY_STOP_MAX_FAILURES,
                    exc,
                )
                if failures[0] >= BB_EARLY_STOP_MAX_FAILURES:
                    logger.warning(
                        "BB early stop setelah %d kegagalan should_stop_fn beruntun",
                        failures[0],
                    )
                    return True
                return False
            failures[0] = 0
            last_check_time = clock()
            return stopped

        remaining_budget = remaining
        max_chunks = math.ceil(remaining / poll_s)
        for _ in range(max_chunks):
            if check_stop():
                return True
            clock_remaining = target_time - clock()
            effective = min(clock_remaining, remaining_budget)
            if effective <= 0:
                break
            chunk = min(poll_s, effective)
            sleep(chunk)
            remaining_budget -= chunk

        if last_check_time is None or (clock() - last_check_time) >= poll_s - 1e-9:
            return check_stop()
        return False

    @classmethod
    def _validate_units(cls, plan: BattlePlan, slots: dict[str, ArmySlot]) -> None:
        for action in plan.actions:
            if action.type == "end":
                break
            if action.type in ("deploy", "hero_ability"):
                cls._slot_for_action(action, slots)

    @staticmethod
    def _slot_for_action(action: Action, slots: dict[str, ArmySlot]) -> ArmySlot:
        if action.unit is None or action.unit not in slots:
            raise ValueError(f"BattlePlan references unknown army slot: {action.unit!r}")
        return slots[action.unit]

    def _write_overlay(
        self,
        plan: BattlePlan,
        slots: dict[str, ArmySlot],
        device: Device,
        *,
        stage: int,
        frame: Image | None = None,
        overlay_name: str | None = None,
    ) -> Path:
        image = frame.copy() if frame is not None else device.screenshot()
        markers = self._overlay_markers(plan, slots)
        for point, color in markers:
            cv2.circle(image, point, TAP_MARKER_RADIUS, color, thickness=3)

        self.debug_out.mkdir(parents=True, exist_ok=True)
        output = self.debug_out / (overlay_name or f"bb_stage{stage}_overlay.png")
        if not cv2.imwrite(str(output), image):
            raise OSError(f"Could not write Builder Base overlay to {output}")
        logger.info("BB stage=%d tap overlay saved to %s", stage, output)
        return output

    @classmethod
    def _overlay_markers(
        cls,
        plan: BattlePlan,
        slots: dict[str, ArmySlot],
    ) -> list[tuple[Point, tuple[int, int, int]]]:
        markers: list[tuple[Point, tuple[int, int, int]]] = []
        for action in plan.actions:
            if action.type == "end":
                break
            if action.type not in ("deploy", "hero_ability"):
                continue
            slot = cls._slot_for_action(action, slots)
            if not slot.ready:
                continue
            if action.type == "deploy":
                if action.pos is None:
                    raise ValueError(f"deploy action for {slot.name} has no target")
                markers.append((slot.slot_pos, (0, 255, 0)))
                markers.extend([(action.pos, (0, 128, 255))] * action.count)
            else:
                # Re-tap slot untuk troop active ability / hero rechargeable ability.
                markers.append((slot.slot_pos, (255, 255, 0)))
        return markers

    @classmethod
    def _tap_points(cls, plan: BattlePlan, slots: dict[str, ArmySlot]) -> list[Point]:
        return [point for point, _ in cls._overlay_markers(plan, slots)]
