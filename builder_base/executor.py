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
- Guard kartu mati (T56): sebelum re-tap slot ``hero_ability`` (ability hero, active ability
  troop, toggle Mortar<->Wheels Cannon Cart), frame terakhir yang sudah di-poll (``latest_frame_fn``
  atau frame milik ``should_stop_fn``) dicek; kartu abu-abu murni (saturasi ~0) = unit mati,
  tap dilewati. Tanpa frame poll (dry-run / fast run) tidak ada screenshot tambahan.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
import math
from pathlib import Path
import time

import cv2
import numpy as np

from core.contracts import Action, ArmySlot, BattlePlan, Device, Image, Point, ScreenProfile
from executor.config import (
    DEBUG_OUT,
    REPEAT_TAP_DELAY_MS,
    SLOT_SELECT_DELAY_MS,
    TAP_MARKER_RADIUS,
)

logger = logging.getLogger(__name__)

BB_EARLY_STOP_POLL_S: float = 1.0
BB_EARLY_STOP_MAX_FAILURES: int = 3
# Kartu BB mati = abu-abu murni (S ~ 0). p75 saturasi artwork di bawah ini = kartu mati.
BB_DEAD_CARD_MAX_SAT_P75: float = 22.0
# Kotak artwork kartu relatif ke slot_pos (koordinat referensi 2400x1080, diskalakan).
BB_CARD_ART_HALF_W: int = 44
BB_CARD_ART_DY: tuple[int, int] = (-30, 60)
BB_BATTLE_CARD_HALF_W_REF: int = 50
BB_BATTLE_CARD_HALF_H_REF: int = 70


def _is_safe_battlefield_point(
    pos: Point,
    screen_size: tuple[int, int],
    army: list[ArmySlot],
) -> bool:
    """Reject off-screen targets and points inside a visible bottom army card."""
    w, h = screen_size
    x, y = pos
    if not (0 <= x < w and 0 <= y < h):
        return False

    scale = h / 1080.0
    card_half_w = BB_BATTLE_CARD_HALF_W_REF * scale
    card_half_h = BB_BATTLE_CARD_HALF_H_REF * scale
    return not any(
        slot.slot_pos[1] > h * 0.75
        and abs(x - slot.slot_pos[0]) <= card_half_w
        and y >= slot.slot_pos[1] - card_half_h
        for slot in army
    )


def _is_slot_card_alive(frame: Image | None, slot_pos: Point, profile: ScreenProfile | None = None) -> bool:
    """True bila artwork kartu di sekitar ``slot_pos`` berwarna (p75 saturasi >= ambang).

    Frame kosong/tidak valid -> True (ragu = tetap tap, perilaku lama).
    """
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] < 3:
        return True
    h, w = frame.shape[:2]
    if profile is None:
        profile = ScreenProfile(screen_size=(w, h))
    scale = profile.scale
    x, y = slot_pos
    x0 = max(0, int(round(x - BB_CARD_ART_HALF_W * scale)))
    x1 = min(w, int(round(x + BB_CARD_ART_HALF_W * scale)))
    y0 = max(0, int(round(y + BB_CARD_ART_DY[0] * scale)))
    y1 = min(h, int(round(y + BB_CARD_ART_DY[1] * scale)))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return True
    hsv = cv2.cvtColor(np.ascontiguousarray(frame[y0:y1, x0:x1, :3]), cv2.COLOR_BGR2HSV)
    return float(np.percentile(hsv[:, :, 1], 75)) >= BB_DEAD_CARD_MAX_SAT_P75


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
        latest_frame_fn: Callable[[], Image | None] | None = None,
    ) -> int:
        """Jalankan ``BattlePlan`` untuk satu stage Builder Base.

        ``overlay_name``: nama file overlay di ``debug_out`` (default
        ``bb_stage{stage}_overlay.png``); path terakhir disimpan di ``last_overlay_path``.
        ``latest_frame_fn``: frame terakhir yang sudah di-poll pemanggil (mis. oleh
        ``should_stop_fn``), dipakai guard kartu mati sebelum tap ``hero_ability``.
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

        if latest_frame_fn is None and should_stop_fn is not None and hasattr(should_stop_fn, "last_frame"):
            # should_stop_fn pipeline menyimpan frame poll terakhirnya: 0 screenshot tambahan.
            latest_frame_fn = lambda: getattr(should_stop_fn, "last_frame", None)  # noqa: E731

        executed = 0
        stop_failures = [0]
        unit_deployed_at: dict[str, float] = {}
        unit_planned_deploy_t: dict[str, int] = {}
        unit_last_ability_at: dict[str, float] = {}
        unit_last_ability_t: dict[str, int] = {}
        screen_size = device.screen_size()
        started_at = clock()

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
            if action.type == "hero_ability" and action.unit is not None:
                unit = action.unit
                if unit in unit_deployed_at:
                    deploy_gap = max(
                        0.0, (action.t_ms - unit_planned_deploy_t[unit]) / 1000.0
                    )
                    target_time = max(target_time, unit_deployed_at[unit] + deploy_gap)
                if unit in unit_last_ability_at:
                    ability_gap = max(
                        0.0, (action.t_ms - unit_last_ability_t[unit]) / 1000.0
                    )
                    target_time = max(target_time, unit_last_ability_at[unit] + ability_gap)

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
                if action.pos is not None and not _is_safe_battlefield_point(
                    action.pos, screen_size, army
                ):
                    logger.warning(
                        "BB stage=%d skipping unsafe %s target for %s at %s "
                        "(screen=%s; outside battlefield or overlaps army card)",
                        stage,
                        action.type,
                        action.unit,
                        action.pos,
                        screen_size,
                    )
                    continue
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

                if action.type == "deploy" and action.pos is not None:
                    if not _is_safe_battlefield_point(action.pos, screen_size, army):
                        logger.warning(
                            "BB stage=%d skipping unsafe %s target for %s at %s "
                            "(screen=%s; outside battlefield or overlaps army card)",
                            stage,
                            action.type,
                            slot.name,
                            action.pos,
                            screen_size,
                        )
                        continue

                if action.type == "hero_ability" and not self._card_alive(latest_frame_fn, slot):
                    logger.info("BB stage=%d skip ability %s (kartu mati/grayscale)", stage, slot.name)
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
                    # Preserve the old timeline for fixed executor pauses; excess tap time is drift.
                    expected_deploy_overhead = (
                        max(0, SLOT_SELECT_DELAY_MS)
                        + max(0, REPEAT_TAP_DELAY_MS) * max(0, action.count - 1)
                    ) / 1000.0
                    unit_deployed_at[slot.name] = clock() - expected_deploy_overhead
                    unit_planned_deploy_t[slot.name] = action.t_ms
                elif action.type == "hero_ability":
                    unit_last_ability_at[slot.name] = clock()
                    unit_last_ability_t[slot.name] = action.t_ms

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

    @staticmethod
    def _card_alive(latest_frame_fn: Callable[[], Image | None] | None, slot: ArmySlot) -> bool:
        if latest_frame_fn is None:
            return True
        try:
            frame = latest_frame_fn()
        except Exception as exc:  # noqa: BLE001 - guard tidak boleh memutus battle
            logger.warning("BB latest_frame_fn gagal, ability tetap ditap: %s", exc)
            return True
        return _is_slot_card_alive(frame, slot.slot_pos)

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

        h, w = image.shape[:2]
        labels: dict[Point, list[str]] = {}
        deploy_count = 0
        cannon_cart_toggles = 0
        abbreviations = {
            "boxer_giant": "BG",
            "cannon_cart": "CC",
            "battle_machine": "BM",
            "baby_dragon": "BD",
            "baby_dragon_2": "BD2",
            "sneaky_archer": "SA",
            "raged_barbarian": "RB",
            "bomber": "Bo",
        }
        for action in plan.actions:
            if action.type == "end":
                break
            if action.type == "deploy" and action.pos is not None:
                slot = self._slot_for_action(action, slots)
                if not slot.ready:
                    continue
                label = abbreviations.get(action.unit or "", (action.unit or "U")[:3].upper())
                point_labels = labels.setdefault(action.pos, [])
                if label not in point_labels:
                    point_labels.append(label)
                deploy_count += action.count
            elif action.type == "hero_ability" and action.unit == "cannon_cart":
                cannon_cart_toggles += 1

        for point, point_labels in labels.items():
            label = "/".join(point_labels)
            text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)
            x = max(3, min(point[0] + 12, w - text_size[0] - 3))
            y = max(text_size[1] + 3, min(point[1] - 12, h - 3))
            cv2.putText(
                image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 0, 0), thickness=3, lineType=cv2.LINE_AA,
            )
            cv2.putText(
                image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), thickness=1, lineType=cv2.LINE_AA,
            )

        summary = f"Deploy: {deploy_count} | CC toggles: {cannon_cart_toggles}"
        summary_size, _ = cv2.getTextSize(summary, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        summary_x = max(4, w - summary_size[0] - 14)
        summary_y = int(h * 0.23)
        summary_y = min(max(summary_size[1] + 4, summary_y), h - 4)
        cv2.putText(
            image, summary, (summary_x, summary_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (0, 0, 0), thickness=3, lineType=cv2.LINE_AA,
        )
        cv2.putText(
            image, summary, (summary_x, summary_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (255, 255, 255), thickness=1, lineType=cv2.LINE_AA,
        )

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
