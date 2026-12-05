"""Navigasi UI Builder Base 2.0 (Desa Tukang) yang aman & bahasa-independen.

Prinsip keamanan:
- Default ``dry_run=True`` (log target tap, 0 tap ke device).
- Jika detector tidak tersedia (``available=False`` / ``result_available=False``),
  segera berhenti dengan status ``detector_unavailable`` tanpa menyentuh ``device``.
- Men-tap HANYA pada state tombol dikenal (``bb_result``, ``bb_home``, ``bb_attack_menu``)
  dengan ``action_pos is not None``. 0 tap buta pada ``unknown``.
- Setiap frame diperiksa orientasinya: layar portrait langsung menghentikan navigasi.
- Saat layar scouting BB terdeteksi setelah navigasi live (``taps > 0``), tunggu jeda
  ``settle_s`` lalu ambil 1 frame segar agar kabut awan selesai hilang sebelum analisis.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import math
import time
from typing import Any

from core.contracts import Device, Image
from executor.config import (
    NAV_MAX_STEPS,
    NAV_MAX_UNKNOWN_POLLS,
    NAV_POLL_S,
    NAV_RETURN_HOME_TIMEOUT_S,
    NAV_STEP_DELAY_S,
)

logger = logging.getLogger(__name__)

BB_NAV_TAP_STATES: frozenset[str] = frozenset((
    "bb_result",
    "bb_home",
    "bb_attack_menu",
))
BB_NAV_SETTLE_S: float = 1.0


@dataclass(frozen=True)
class BBNavResult:
    status: str
    steps: int
    taps: int
    last_state: str
    reason: str


def _is_portrait(frame: Image) -> bool:
    shape = getattr(frame, "shape", None)
    return shape is not None and len(shape) >= 2 and shape[0] > shape[1]


def _can_detect_bb_result(detector: Any) -> bool:
    if detector is None:
        return False
    res_avail = getattr(detector, "result_available", None)
    if res_avail is not None:
        return bool(res_avail)
    return bool(getattr(detector, "available", False))


def bb_navigate_to_scouting(
    device: Device,
    detector: Any,
    *,
    is_scouting_fn: Callable[[Image], bool],
    dry_run: bool = True,
    max_steps: int = NAV_MAX_STEPS,
    step_delay_s: float = NAV_STEP_DELAY_S,
    poll_s: float = NAV_POLL_S,
    max_unknown_polls: int = NAV_MAX_UNKNOWN_POLLS,
    settle_s: float = BB_NAV_SETTLE_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[BBNavResult, Image | None]:
    """Navigasi aman Builder Base menuju layar scouting (``BB_HOME -> BB_ATTACK_MENU -> scouting``).

    Loop dibatasi oleh ``max_steps`` dan ``max_unknown_polls`` sehingga selalu berhenti
    meski ``clock`` tidak berjalan.
    """
    if detector is None or not getattr(detector, "available", False):
        return (
            BBNavResult(
                "detector_unavailable",
                0,
                0,
                "unknown",
                "detector BB tidak tersedia",
            ),
            None,
        )

    if max_steps < 0:
        raise ValueError("max_steps must be >= 0")
    if max_unknown_polls < 1:
        raise ValueError("max_unknown_polls must be >= 1")
    if not math.isfinite(step_delay_s) or step_delay_s < 0:
        raise ValueError("step_delay_s must be finite and >= 0")
    if not math.isfinite(poll_s) or poll_s <= 0:
        raise ValueError("poll_s must be finite and > 0")
    if not math.isfinite(settle_s) or settle_s < 0:
        raise ValueError("settle_s must be finite and >= 0")

    steps = 0
    taps = 0
    unknown_polls = 0
    last_state = "unknown"
    _ = clock  # Disimpan pada signature untuk konsistensi & ekstensi telemetry.

    budget = max_steps + (max_steps + 1) * max_unknown_polls
    for _ in range(budget):
        frame = device.screenshot()
        if _is_portrait(frame):
            return (
                BBNavResult("portrait", steps, taps, "unknown", "layar portrait"),
                None,
            )

        obs = detector.classify(frame)
        last_state = getattr(obs, "state", "unknown")
        action_pos = getattr(obs, "action_pos", None)

        if last_state in BB_NAV_TAP_STATES and action_pos is not None:
            unknown_polls = 0
            if dry_run:
                logger.info("BB dry-run: akan tap %s di (%s, %s)", last_state, *action_pos)
                return (
                    BBNavResult(
                        "dry_run_nav",
                        steps + 1,
                        0,
                        last_state,
                        f"dry-run: tap {last_state} dilewati",
                    ),
                    frame,
                )
            if taps >= max_steps:
                return (
                    BBNavResult(
                        "timeout",
                        steps,
                        taps,
                        last_state,
                        "batas langkah navigasi BB tercapai",
                    ),
                    None,
                )
            device.tap(*action_pos)
            taps += 1
            steps += 1
            sleep(step_delay_s)
        else:
            if last_state == "unknown" and is_scouting_fn(frame):
                if taps > 0 and not dry_run and settle_s > 0:
                    sleep(settle_s)
                    frame = device.screenshot()
                    if _is_portrait(frame):
                        return (
                            BBNavResult("portrait", steps, taps, "unknown", "layar portrait"),
                            None,
                        )
                return (
                    BBNavResult(
                        "scouting",
                        steps,
                        taps,
                        "scouting",
                        "layar scouting BB terdeteksi",
                    ),
                    frame,
                )
            unknown_polls += 1
            if unknown_polls >= max_unknown_polls:
                return (
                    BBNavResult(
                        "timeout",
                        steps,
                        taps,
                        last_state,
                        "layar BB tidak dikenal melebihi batas polling",
                    ),
                    None,
                )
            sleep(poll_s)

    return (
        BBNavResult(
            "timeout",
            steps,
            taps,
            last_state,
            "batas langkah navigasi BB tercapai",
        ),
        None,
    )


def bb_tap_return_home(
    device: Device,
    detector: Any,
    *,
    dry_run: bool = True,
    timeout_s: float = NAV_RETURN_HOME_TIMEOUT_S,
    poll_s: float = NAV_POLL_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> BBNavResult:
    """Tap tombol Return Home pada layar ``bb_result``, lalu tunggu ``bb_home`` dengan batas waktu ketat."""
    if not _can_detect_bb_result(detector):
        return BBNavResult(
            "detector_unavailable",
            0,
            0,
            "unknown",
            "detector BB tidak tersedia",
        )

    if not math.isfinite(timeout_s) or timeout_s < 0:
        raise ValueError("timeout_s must be finite and >= 0")
    if not math.isfinite(poll_s) or poll_s <= 0:
        raise ValueError("poll_s must be finite and > 0")

    frame = device.screenshot()
    if _is_portrait(frame):
        return BBNavResult("portrait", 0, 0, "unknown", "layar portrait")

    obs = detector.classify(frame)
    state = getattr(obs, "state", "unknown")
    action_pos = getattr(obs, "action_pos", None)

    if state == "bb_home":
        return BBNavResult("home", 0, 0, "bb_home", "sudah di BB home")
    if state != "bb_result" or action_pos is None:
        return BBNavResult("timeout", 0, 0, state, "bukan layar result BB")
    if dry_run:
        logger.info("BB dry-run: akan tap Return Home di (%s, %s)", *action_pos)
        return BBNavResult(
            "dry_run_nav",
            1,
            0,
            "bb_result",
            "dry-run: tap Return Home BB dilewati",
        )

    device.tap(*action_pos)
    deadline = clock() + timeout_s
    max_polls = math.ceil(timeout_s / poll_s) if timeout_s > 0 else 0

    for _ in range(max_polls):
        remaining = deadline - clock()
        if remaining <= 0:
            break
        sleep(min(poll_s, remaining))
        frame = device.screenshot()
        if _is_portrait(frame):
            return BBNavResult("portrait", 1, 1, "unknown", "layar portrait")
        obs = detector.classify(frame)
        state = getattr(obs, "state", "unknown")
        if state == "bb_home":
            return BBNavResult("home", 1, 1, "bb_home", "layar BB home terdeteksi")

    return BBNavResult(
        "timeout",
        1,
        1,
        state,
        "batas waktu kembali ke BB home tercapai",
    )
