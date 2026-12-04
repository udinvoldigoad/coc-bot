from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2

from core.contracts import Action, ArmySlot, BattlePlan, Device, Point

from .config import DEBUG_OUT, OVERLAY_FILENAME, TAP_MARKER_RADIUS

logger = logging.getLogger(__name__)


class Executor:
    def __init__(self, debug_out: str | Path = DEBUG_OUT) -> None:
        self.debug_out = Path(debug_out)

    def execute(
        self,
        plan: BattlePlan,
        army: list[ArmySlot],
        device: Device,
        dry_run: bool = True,
    ) -> None:
        slots = {slot.name: slot for slot in army}
        self._validate_units(plan, slots)

        if dry_run:
            self._write_overlay(plan, slots, device)
            for action in plan.actions:
                if action.type == "end":
                    logger.info("Dry run at t=%d ms: end, timeline stops here", action.t_ms)
                    break
                logger.info(
                    "Dry run at t=%d ms: %s unit=%s pos=%s count=%d note=%s",
                    action.t_ms, action.type, action.unit, action.pos, action.count, action.note,
                )
            return

        started_at = time.monotonic()
        for action in plan.actions:
            if action.type == "end":
                # end = stop sending actions; never a tap (not the End Battle button).
                logger.info("Timeline end at t=%d ms: executor stops sending actions", action.t_ms)
                break
            delay = started_at + action.t_ms / 1000 - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            if action.type in ("deploy", "spell", "hero_ability"):
                slot = self._slot_for_action(action, slots)
                if not slot.ready:
                    logger.info("Skipping action for not-ready slot %s", slot.name)
                    continue
                device.tap(*slot.slot_pos)
                if action.type in ("deploy", "spell"):
                    if action.pos is None:
                        raise ValueError(f"{action.type} action for {slot.name} has no target")
                    for _ in range(action.count):
                        device.tap(*action.pos)
                logger.info("Executed action at t=%d ms: %s %s", action.t_ms, action.type, slot.name)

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
    ) -> Path:
        image = device.screenshot()
        points = self._tap_points(plan, slots)
        for index, point in enumerate(points):
            color = (0, 255, 0) if index % 2 == 0 else (0, 128, 255)
            cv2.circle(image, point, TAP_MARKER_RADIUS, color, thickness=3)

        self.debug_out.mkdir(parents=True, exist_ok=True)
        output = self.debug_out / OVERLAY_FILENAME
        if not cv2.imwrite(str(output), image):
            raise OSError(f"Could not write dry-run overlay to {output}")
        logger.info("Dry-run tap overlay saved to %s", output)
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
