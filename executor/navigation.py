"""Bounded, language-independent navigation using detector-provided buttons."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import time

from core.contracts import Image
from executor.config import (
    NAV_MAX_STEPS,
    NAV_MAX_UNKNOWN_POLLS,
    NAV_POLL_S,
    NAV_RETURN_HOME_TIMEOUT_S,
    NAV_SCOUTING_SETTLE_S,
    NAV_STEP_DELAY_S,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NavResult:
    status: str
    steps: int
    taps: int
    last_state: str
    reason: str


def tap_return_home(
    device, detector, *, dry_run: bool = True,
    timeout_s: float = NAV_RETURN_HOME_TIMEOUT_S,
    poll_s: float = NAV_POLL_S, initial_polls: int = 3,
    clock=time.monotonic, sleep=time.sleep,
) -> NavResult:
    """Tap only a detected result button, then wait a bounded time for home."""
    if not getattr(detector, "available", True):
        return NavResult("detector_unavailable", 0, 0, "unknown", "detector tidak tersedia")
    if not math.isfinite(timeout_s) or timeout_s < 0:
        raise ValueError("timeout_s must be finite and nonnegative")
    if not math.isfinite(poll_s) or poll_s <= 0:
        raise ValueError("poll_s must be finite and positive")
    initial_deadline = clock() + timeout_s
    frame = device.screenshot()
    if frame.shape[0] > frame.shape[1]:
        return NavResult("portrait", 0, 0, "unknown", "layar portrait")
    obs = detector.classify(frame)
    for _ in range(max(0, initial_polls)):
        if obs.state != "unknown":
            break
        remaining = initial_deadline - clock()
        if remaining <= 0:
            break
        sleep(min(poll_s, remaining))
        frame = device.screenshot()
        if frame.shape[0] > frame.shape[1]:
            return NavResult("portrait", 0, 0, "unknown", "layar portrait")
        obs = detector.classify(frame)
    if obs.state == "home":
        return NavResult("home", 0, 0, "home", "sudah di home")
    if obs.state != "result" or obs.action_pos is None:
        return NavResult("timeout", 0, 0, obs.state, "bukan layar result")
    if dry_run:
        logger.info("akan tap Ke Beranda di (%s, %s)", *obs.action_pos)
        return NavResult("dry_run_nav", 1, 0, "result", "dry-run: tap Ke Beranda dilewati")
    device.tap(*obs.action_pos)
    deadline = clock() + timeout_s
    # The iteration cap also protects callers with a stalled injected clock.
    for _ in range(math.ceil(timeout_s / poll_s)):
        remaining = deadline - clock()
        if remaining <= 0:
            break
        sleep(min(poll_s, remaining))
        frame = device.screenshot()
        if frame.shape[0] > frame.shape[1]:
            return NavResult("portrait", 1, 1, "unknown", "layar portrait")
        obs = detector.classify(frame)
        if obs.state == "home":
            return NavResult("home", 1, 1, "home", "layar home terdeteksi")
    return NavResult("timeout", 1, 1, obs.state, "batas waktu kembali ke home tercapai")


def navigate_to_scouting(
    device, detector, *, is_scouting_fn, dry_run: bool = True,
    max_steps: int = NAV_MAX_STEPS, step_delay_s: float = NAV_STEP_DELAY_S,
    poll_s: float = NAV_POLL_S, max_unknown_polls: int = NAV_MAX_UNKNOWN_POLLS,
    settle_s: float = NAV_SCOUTING_SETTLE_S,
    clock=time.monotonic, sleep=time.sleep,
) -> tuple[NavResult, Image | None]:
    """Follow known UI buttons; unknown frames are only inspected or polled.

    Tap and consecutive-poll budgets bound the loop independently of ``clock``.
    A portrait frame stops further actions; previous taps remain in the counts.
    """
    if not getattr(detector, "available", True):
        return NavResult("detector_unavailable", 0, 0, "unknown", "detector tidak tersedia"), None
    steps = taps = unknown_polls = 0
    last_frame: Image | None = None
    last_state = "unknown"
    # At most max_steps taps, with a bounded run of polls between each tap.
    budget = max(0, max_steps) + (max(0, max_steps) + 1) * max(1, max_unknown_polls)
    for _ in range(budget):
        frame = device.screenshot()
        if frame.shape[0] > frame.shape[1]:
            return NavResult("portrait", steps, taps, "unknown", "layar portrait"), None
        last_frame = frame
        obs = detector.classify(frame)
        last_state = obs.state
        if obs.state in ("result", "home", "attack_menu", "army_confirm") and obs.action_pos is not None:
            unknown_polls = 0
            if dry_run:
                logger.info("akan tap %s di (%s, %s)", obs.state, *obs.action_pos)
                return NavResult("dry_run_nav", steps + 1, 0, obs.state,
                                 f"dry-run: tap {obs.state} dilewati"), frame
            if taps >= max_steps:
                return NavResult("timeout", steps, taps, obs.state,
                                 "batas langkah navigasi tercapai"), last_frame
            device.tap(*obs.action_pos)
            taps += 1
            steps += 1
            sleep(step_delay_s)
        else:
            if obs.state == "unknown" and is_scouting_fn(frame):
                if (taps > 0 or unknown_polls > 0) and not dry_run and settle_s > 0:
                    sleep(settle_s)
                    fresh = device.screenshot()
                    if fresh.shape[0] > fresh.shape[1]:
                        return NavResult("portrait", steps, taps, "unknown", "layar portrait"), None
                    last_frame = fresh
                    if not is_scouting_fn(fresh):
                        unknown_polls += 1
                        if unknown_polls >= max_unknown_polls:
                            return NavResult("timeout", steps, taps, obs.state,
                                             "layar tidak dikenal melebihi batas polling"), last_frame
                        sleep(poll_s)
                        continue
                    frame = fresh
                return NavResult("scouting", steps, taps, "scouting",
                                 "layar scouting terdeteksi"), frame
            unknown_polls += 1
            if unknown_polls >= max_unknown_polls:
                return NavResult("timeout", steps, taps, obs.state,
                                 "layar tidak dikenal melebihi batas polling"), last_frame
            sleep(poll_s)
    return NavResult("timeout", steps, taps, last_state, "batas langkah navigasi tercapai"), last_frame
