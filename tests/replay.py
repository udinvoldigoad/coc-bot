"""Offline adapters for replaying real screenshot fixtures through the pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from core.contracts import Point

DEFAULT_FIXTURE_DIR = Path(__file__).parent / "fixtures" / "bases"


class ReplayDevice:
    """Device protocol implementation that replays PNGs and records device calls."""

    def __init__(self, fixture_dir: str | Path = DEFAULT_FIXTURE_DIR) -> None:
        source = Path(fixture_dir)
        paths = [source] if source.is_file() else sorted(source.glob("*.png"))
        if not paths:
            raise FileNotFoundError(f"No PNG fixtures found in {fixture_dir}")
        self._paths = paths
        self._frames: list[np.ndarray | None] = [None] * len(paths)
        self._index = 0
        self.taps: list[Point] = []
        self.swipes: list[tuple[Point, Point, int]] = []
        self.zoom_out_calls = 0
        self.pans: list[Point] = []
        self.screenshot_calls = 0

    def screenshot(self) -> np.ndarray:
        frame = self._load(min(self._index, len(self._paths) - 1))
        self._index += 1
        self.screenshot_calls += 1
        return frame.copy()

    def screen_size(self) -> tuple[int, int]:
        frame = self._load(0)
        return frame.shape[1], frame.shape[0]

    def _load(self, index: int) -> np.ndarray:
        frame = self._frames[index]
        if frame is None:
            frame = cv2.imread(str(self._paths[index]), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Could not read replay fixture: {self._paths[index]}")
            self._frames[index] = frame
        return frame

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        self.swipes.append(((x1, y1), (x2, y2), duration_ms))

    def zoom_out(self) -> None:
        self.zoom_out_calls += 1

    def pan(self, dx: int, dy: int) -> None:
        self.pans.append((dx, dy))


def fake_llm(messages: list[dict], timeout_s: float) -> str:
    """Return one valid minimal deployment plan using the prompt's available inputs."""
    del timeout_s
    payload = json.loads(messages[-1]["content"])
    spawn = next(iter(payload["spawns"]), None)
    unit = next(
        (slot for slot in payload["army"] if slot[1] != "spell" and slot[2] > 0),
        None,
    )
    if spawn is None or unit is None:
        raise ValueError("A valid deploy plan needs an available spawn and non-spell unit")
    return json.dumps({
        "reasoning": "Deploy one available troop.",
        "actions": [{
            "t_ms": 0,
            "type": "deploy",
            "unit": unit[0],
            "spawn_id": spawn[0],
            "count": 1,
        }],
    })


def spell_fake_llm(messages: list[dict], timeout_s: float) -> str:
    """Deploy troops and spells, leaving CORE-to-AD lightning retargeting to strategy.

    Keep fake_llm minimal for test_main; this helper also exercises path spells.
    """
    del timeout_s
    payload = json.loads(messages[-1]["content"])
    troop = next(slot for slot in payload["army"] if slot[1] == "troop" and slot[2] > 0)
    side = payload.get("weak", payload["spawns"][0][1])
    actions = [{
        "t_ms": 0, "type": "deploy", "unit": troop[0], "side": side, "count": troop[2],
    }]
    targets = {"lightning": "CORE", "clone": "PATH2", "haste": "PATH1"}
    for unit, kind, count in payload["army"]:
        if kind == "spell" and unit in targets and count > 0:
            actions.append({
                "t_ms": 2000 + len(actions) * 500, "type": "spell", "unit": unit,
                "target": targets[unit], "count": count,
            })
    return json.dumps({"reasoning": "Deploy troops and support their path with spells.", "actions": actions})


def garbage_llm(messages: list[dict], timeout_s: float) -> str:
    """Return invalid text to exercise LLMStrategy's rule-based fallback."""
    del messages, timeout_s
    return "not a JSON battle plan"
