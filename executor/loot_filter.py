"""Loot filtering and bounded scouting before planning an attack."""

from __future__ import annotations

import logging
import time

from core.contracts import BaseAnalysis, Corner, Device, Image, Loot, Point, ScreenProfile, Vision

from .config import (
    MAX_SKIPS,
    MIN_DARK_ELIXIR,
    MIN_ELIXIR,
    MIN_GOLD,
    NEXT_BUTTON_REF,
    NEXT_DELAY_S,
)

logger = logging.getLogger(__name__)


def loot_ok(loot: Loot, min_gold: int, min_elixir: int, min_dark: int) -> bool:
    """Require ALL resource thresholds (inclusive); a zero threshold is ignored."""
    return all(
        minimum == 0 or available >= minimum
        for available, minimum in (
            (loot.gold, min_gold),
            (loot.elixir, min_elixir),
            (loot.dark_elixir, min_dark),
        )
    )


def next_button_pos(profile: ScreenProfile) -> Point:
    """Map the Next button using its distance from the bottom-right corner."""
    return profile.to_screen(NEXT_BUTTON_REF, Corner.BOTTOM_RIGHT)


def skip_base(device: Device, profile: ScreenProfile, dry_run: bool = True) -> None:
    """Log a proposed skip by default; otherwise tap Next and wait for loading."""
    x, y = next_button_pos(profile)
    if dry_run:
        logger.info("akan skip base: tap Next di (%d,%d)", x, y)
        return
    device.tap(x, y)
    time.sleep(NEXT_DELAY_S)


def find_base(
    device: Device,
    vision: Vision,
    profile: ScreenProfile,
    *,
    dry_run: bool = True,
    max_skips: int = MAX_SKIPS,
    min_gold: int = MIN_GOLD,
    min_elixir: int = MIN_ELIXIR,
    min_dark: int = MIN_DARK_ELIXIR,
) -> tuple[Image, BaseAnalysis] | None:
    """Return a qualifying screenshot and analysis, or None when scouting stops.

    At most max_skips Next taps are sent, with up to max_skips + 1 bases
    analyzed (including the initial base). With zero skips, only the initial
    base is checked. Dry run logs the first required skip and returns None
    immediately because it cannot change the screen. Zoom handling belongs
    to the caller; this function does not inspect zoom_ok or move the camera.
    """
    if max_skips < 0:
        raise ValueError("max_skips must be nonnegative")

    for skipped in range(max_skips + 1):
        image = device.screenshot()
        base = vision.analyze_base(image)
        if loot_ok(base.loot, min_gold, min_elixir, min_dark):
            return image, base
        if skipped == max_skips:
            logger.info("Batas skip base tercapai: %d", max_skips)
            return None
        skip_base(device, profile, dry_run=dry_run)
        if dry_run:
            return None
    return None
