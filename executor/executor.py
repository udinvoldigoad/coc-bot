from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from pathlib import Path

import cv2

from core.contracts import Action, ArmySlot, BattlePlan, Device, Image, Point

from .config import (
    DEBUG_OUT, OVERLAY_FILENAME, TAP_MARKER_RADIUS,
    SLOT_SELECT_DELAY_MS, REPEAT_TAP_DELAY_MS,
)

logger = logging.getLogger(__name__)

EARLY_STOP_POLL_S: float = 1.0
_BATTLE_CARD_HALF_W_REF: int = 50
_BATTLE_CARD_HALF_H_REF: int = 70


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
    card_half_w = _BATTLE_CARD_HALF_W_REF * scale
    card_half_h = _BATTLE_CARD_HALF_H_REF * scale
    return not any(
        slot.slot_pos[1] > h * 0.75
        and abs(x - slot.slot_pos[0]) <= card_half_w
        and y >= slot.slot_pos[1] - card_half_h
        for slot in army
    )


class Executor:
    def __init__(
        self,
        debug_out: str | Path = DEBUG_OUT,
        *,
        early_stop_poll_s: float = EARLY_STOP_POLL_S,
    ) -> None:
        if not math.isfinite(early_stop_poll_s) or early_stop_poll_s <= 0:
            raise ValueError("early_stop_poll_s must be finite and > 0")
        self.debug_out = Path(debug_out)
        self.early_stop_poll_s = early_stop_poll_s

    def execute(
        self,
        plan: BattlePlan,
        army: list[ArmySlot],
        device: Device,
        dry_run: bool = True,
        *,
        frame: Image | None = None,
        should_stop_fn: Callable[[], bool] | None = None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        clock_fn = time.monotonic if clock is None else clock
        sleep_fn = time.sleep if sleep is None else sleep

        slots: dict[str, ArmySlot] = {}
        for slot in army:
            slots.setdefault(slot.name, slot)
        self._validate_units(plan, slots)

        if dry_run or frame is not None:
            self._write_overlay(plan, slots, device, frame=frame)

        if dry_run:
            for action in plan.actions:
                if action.type == "end":
                    logger.info("Dry run at t=%d ms: end, timeline stops here", action.t_ms)
                    break
                logger.info(
                    "Dry run at t=%d ms: %s unit=%s pos=%s count=%d note=%s",
                    action.t_ms, action.type, action.unit, action.pos, action.count, action.note,
                )
            return

        hero_units = {
            a.unit for a in plan.actions if a.type == "hero_ability" and a.unit is not None
        }
        hero_deployed_at: dict[str, float] = {}
        hero_planned_t: dict[str, int] = {}

        screen_size = device.screen_size()
        started_at = clock_fn()
        for action in plan.actions:
            if action.type == "end":
                # end = stop sending actions; never a tap (not the End Battle button).
                logger.info("Timeline end at t=%d ms: executor stops sending actions", action.t_ms)
                break

            target_time = started_at + action.t_ms / 1000.0
            if action.type == "hero_ability" and action.unit in hero_deployed_at:
                min_gap_s = max(0.0, (action.t_ms - hero_planned_t[action.unit]) / 1000.0)
                target_time = max(target_time, hero_deployed_at[action.unit] + min_gap_s)

            if self._wait_until(
                target_time,
                should_stop_fn=should_stop_fn,
                clock=clock_fn,
                sleep=sleep_fn,
            ):
                logger.info(
                    "Early stop before t=%d ms: %s unit=%s note=%s",
                    action.t_ms, action.type, action.unit, action.note,
                )
                break

            if action.type in ("deploy", "spell", "hero_ability"):
                slot = self._slot_for_action(action, slots)
                if not slot.ready:
                    logger.info("Skipping action for not-ready slot %s", slot.name)
                    continue
                if action.type in ("deploy", "spell") and action.pos is not None:
                    if not _is_safe_battlefield_point(action.pos, screen_size, army):
                        logger.warning(
                            "Skipping unsafe %s target for %s at %s "
                            "(screen=%s; outside battlefield or overlaps army card)",
                            action.type,
                            slot.name,
                            action.pos,
                            screen_size,
                        )
                        continue
                device.tap(*slot.slot_pos)
                if action.type in ("deploy", "spell"):
                    if SLOT_SELECT_DELAY_MS > 0:
                        sleep_fn(SLOT_SELECT_DELAY_MS / 1000.0)
                    if action.pos is None:
                        raise ValueError(f"{action.type} action for {slot.name} has no target")
                    for idx in range(action.count):
                        device.tap(*action.pos)
                        if idx + 1 < action.count and REPEAT_TAP_DELAY_MS > 0:
                            sleep_fn(REPEAT_TAP_DELAY_MS / 1000.0)
                    if action.type == "deploy" and (slot.kind == "hero" or slot.name in hero_units):
                        hero_deployed_at[slot.name] = clock_fn()
                        hero_planned_t[slot.name] = action.t_ms
                logger.info(
                    "Executed action at t=%d ms: %s unit=%s pos=%s count=%d note=%s",
                    action.t_ms, action.type, slot.name, action.pos, action.count, action.note,
                )

    @staticmethod
    def _safe_should_stop(should_stop_fn: Callable[[], bool] | None) -> bool:
        if should_stop_fn is None:
            return False
        try:
            return bool(should_stop_fn())
        except Exception as exc:
            logger.warning("should_stop_fn raised an error; ignoring: %s", exc)
            return False

    def _wait_until(
        self,
        target_time: float,
        *,
        should_stop_fn: Callable[[], bool] | None,
        clock: Callable[[], float],
        sleep: Callable[[float], None],
    ) -> bool:
        remaining = target_time - clock()
        if remaining <= 0:
            return False

        poll_s = self.early_stop_poll_s
        if should_stop_fn is None or remaining <= poll_s:
            sleep(remaining)
            return False

        remaining_budget = remaining
        max_chunks = math.ceil(remaining / poll_s)
        for _ in range(max_chunks):
            if self._safe_should_stop(should_stop_fn):
                return True
            clock_remaining = target_time - clock()
            effective = min(clock_remaining, remaining_budget)
            if effective <= 0:
                break
            chunk = min(poll_s, effective)
            sleep(chunk)
            remaining_budget -= chunk

        return self._safe_should_stop(should_stop_fn)

    @classmethod
    def _validate_units(cls, plan: BattlePlan, slots: dict[str, ArmySlot]) -> None:
        for action in plan.actions:
            if action.type == "end":
                break
            if action.type in ("deploy", "spell", "hero_ability"):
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
        frame: Image | None = None,
    ) -> Path:
        source = frame if frame is not None else device.screenshot()
        if source is None or not hasattr(source, "size") or source.size == 0 or source.ndim != 3:
            raise ValueError("Overlay image must be a non-empty 3D array")
        image = source.copy()
        points = self._tap_points(plan, slots)
        for index, point in enumerate(points):
            color = (0, 255, 0) if index % 2 == 0 else (0, 128, 255)
            cv2.circle(image, point, TAP_MARKER_RADIUS, color, thickness=3)

        self.debug_out.mkdir(parents=True, exist_ok=True)
        output = self.debug_out / OVERLAY_FILENAME
        if not cv2.imwrite(str(output), image):
            raise OSError(f"Could not write battle-plan overlay to {output}")
        logger.info("Battle-plan tap overlay saved to %s", output)
        return output

    @classmethod
    def _tap_points(cls, plan: BattlePlan, slots: dict[str, ArmySlot]) -> list[Point]:
        points: list[Point] = []
        for action in plan.actions:
            if action.type == "end":
                break
            if action.type not in ("deploy", "spell", "hero_ability"):
                continue
            slot = cls._slot_for_action(action, slots)
            if not slot.ready:
                continue
            points.append(slot.slot_pos)
            if action.type in ("deploy", "spell"):
                if action.pos is None:
                    raise ValueError(f"{action.type} action for {slot.name} has no target")
                points.extend([action.pos] * action.count)
        return points
