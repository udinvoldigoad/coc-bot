"""Language-free result stars and percentage, using icons, color and digit crops.

No words, player names, or result screenshots are stored or interpreted. An
unreadable percentage is None; it is never inferred from the number of stars.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import cv2
import numpy as np

from core.contracts import ScreenProfile
from vision.matching import TemplateMatcher
from vision.result_screen import ResultScreenDetector, top_center


@dataclass(frozen=True)
class BattleOutcome:
    stars: int | None
    destruction_pct: int | None


_HOME_STARS = ((965, 185, 1065, 255), (1165, 60, 1235, 115), (1335, 185, 1435, 255))
_BUILDER_STARS = ((920, 220, 1075, 365), (1100, 135, 1300, 310), (1325, 220, 1480, 365))
_DIGIT_REGIONS = {"home": (1110, 145, 1290, 205), "builder": (1050, 438, 1350, 512)}


def _crop(image: np.ndarray, profile: ScreenProfile, bounds: tuple[int, int, int, int]) -> np.ndarray:
    x, y = top_center(profile, *bounds[:2])
    r, b = top_center(profile, *bounds[2:])
    return image[max(0, y):min(image.shape[0], b), max(0, x):min(image.shape[1], r)]


def _holes(glyph: np.ndarray) -> list[tuple[float, float]]:
    contours, hierarchy = cv2.findContours(glyph, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    holes = []
    for contour, link in zip(contours, hierarchy[0]):
        if link[3] < 0 or cv2.contourArea(contour) < glyph.size * .012:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        holes.append((x + w / 2, y + h / 2))
    return holes


@lru_cache(maxsize=1)
def _digit_templates() -> tuple[tuple[str, np.ndarray, int], ...]:
    """Use the approved count/loot glyphs loaded by the shared TemplateMatcher.

    Segmenting the fill makes the same templates work for green HV digits and
    enlarged white BB digits. Each component determines its own matching scale.
    """
    result = []
    for template in TemplateMatcher().templates:
        if template.category not in {"count_digit", "loot_digit"}:
            continue
        mask = (template.gray > 180).astype(np.uint8)
        points = cv2.findNonZero(mask)
        if points is None:
            continue
        x, y, w, h = cv2.boundingRect(points)
        mask = mask[y:y+h, x:x+w]
        result.append((template.label, mask, len(_holes(mask))))
    return tuple(result)


def _digit(glyph: np.ndarray) -> str | None:
    h, w = glyph.shape
    glyph_holes = _holes(glyph)
    holes = len(glyph_holes)
    scores: dict[str, float] = {}
    for label, template, template_holes in _digit_templates():
        if holes != template_holes:
            continue
        th, tw = template.shape
        if holes == 1:
            tx, ty = _holes(template)[0]
            gx, gy = glyph_holes[0]
            if abs(ty / th - gy / h) > .25 or abs(tx / tw - gx / w) > .3:
                continue
        resized = cv2.resize(template, (w, h), interpolation=cv2.INTER_LINEAR) > 0
        aspect = min(w / h, tw / th) / max(w / h, tw / th)
        score = float(np.logical_and(glyph, resized).sum() / max(1, np.logical_or(glyph, resized).sum())) * aspect
        scores[label] = max(scores.get(label, 0), score)
    ranked = sorted(scores, key=scores.get, reverse=True)
    if not ranked or scores[ranked[0]] < .65:
        return None
    if len(ranked) > 1 and scores[ranked[0]] - scores[ranked[1]] < .015:
        return None
    return ranked[0]


def _percentage(image: np.ndarray, profile: ScreenProfile, mode: str) -> int | None:
    bounds = _DIGIT_REGIONS[mode]
    crop = _crop(image, profile, bounds)
    if not crop.size:
        return None
    # Work at reference glyph size to keep connected-component tolerances stable.
    crop = cv2.resize(crop, (bounds[2] - bounds[0], bounds[3] - bounds[1]))
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    if mode == "builder":
        masks = [(hsv[:, :, 1] < 60) & (hsv[:, :, 2] > 180)]
    else:
        green = (hsv[:, :, 0] > 30) & (hsv[:, :, 0] < 90) & (hsv[:, :, 1] > 75)
        if not green.any():
            return None
        peak = float(hsv[:, :, 2][green].max())
        masks = [green & (hsv[:, :, 2] > max(40, peak * fraction)) for fraction in (.45, .52, .60, .65)]
    readings = {_percentage_mask(mask, mode) for mask in masks} - {None}
    return readings.pop() if len(readings) == 1 else None


def _percentage_mask(mask: np.ndarray, mode: str) -> int | None:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    minimum = 35 if mode == "builder" else 24
    components = sorted(
        ((i, x, y, w, h) for i, (x, y, w, h, area) in enumerate(stats[1:], 1)
         if h >= minimum and area >= 25 and y > 0
         and (mode == "builder" or abs(y + h / 2 - 29) <= 9)), key=lambda c: c[1]
    )
    if not 2 <= len(components) <= 4:
        return None
    # Require a real trailing percent symbol: its two holes run diagonally.
    i, x, y, w, h = components[-1]
    percent = (labels[y:y+h, x:x+w] == i).astype(np.uint8)
    holes = _holes(percent)
    if len(holes) != 2 or abs(holes[0][0] - holes[1][0]) < w * .25 or abs(holes[0][1] - holes[1][1]) < h * .25:
        return None
    digits = []
    previous_right = None
    for i, x, y, w, h in components[:-1]:
        if previous_right is not None and not -2 <= x - previous_right <= h * .4:
            return None
        glyph = (labels[y:y+h, x:x+w] == i).astype(np.uint8)
        digit = _digit(glyph)
        if digit is None:
            return None
        digits.append(digit)
        previous_right = x + w
    value = int("".join(digits))
    return value if value <= (200 if mode == "builder" else 100) else None


@lru_cache(maxsize=16)
def _result_detector(mode: str, profile: ScreenProfile):
    if mode == "builder":
        from builder_base.screen_state import BBScreenStateDetector
        return BBScreenStateDetector(profile=profile)
    return ResultScreenDetector(profile=profile)


def read_battle_outcome(
    image: np.ndarray,
    mode: Literal["home", "builder"] = "home",
    profile: ScreenProfile | None = None,
) -> BattleOutcome:
    """Read 0..3 HV / 0..6 BB stars and 0..100 / 0..200 destruction.

    Non-results and malformed frames fail closed. ScreenProfile supplies all
    scaling and insets; passing a mismatched device profile is an error.
    """
    if mode not in {"home", "builder"}:
        raise ValueError("mode must be home or builder")
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        return BattleOutcome(None, None)
    profile = profile or ScreenProfile((image.shape[1], image.shape[0]))
    if profile.screen_size != (image.shape[1], image.shape[0]):
        raise ValueError("Screenshot size differs from ScreenProfile")
    if not _result_detector(mode, profile).is_result_screen(image):
        return BattleOutcome(None, None)
    stars = 0
    for bounds in (_BUILDER_STARS if mode == "builder" else _HOME_STARS):
        crop = _crop(image, profile, bounds)
        if not crop.size:
            return BattleOutcome(None, None)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        if mode == "builder":
            silver = (hsv[:, :, 1] <= 45) & (hsv[:, :, 2] >= 195)
            bronze = (hsv[:, :, 0] >= 8) & (hsv[:, :, 0] <= 32) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 130)
            stars += 2 if silver.mean() >= .18 else int(bronze.mean() >= .18)
        else:
            # 110 retains silver fill under a 0.65 screen dimming factor while
            # rejecting the dark empty silhouettes on real defeat/results.
            stars += int(((hsv[:, :, 1] <= 50) & (hsv[:, :, 2] >= 110)).mean() >= .35)
    return BattleOutcome(stars, _percentage(image, profile, mode))
