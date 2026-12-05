"""Language-independent battle-result detection.

Supports two text-free visual paths so every battle-result variant (1/2/3-star
victory or 0-star defeat, with or without the right-hand gray icon button, in
any game language) is detected accurately:
1. Legacy bottom-center right-hand gray icon button (`return_home_icon.png`),
   offsetting from the matched icon center to the green Return-Home button.
2. Top-center left golden ribbon tail (`result_ribbon_left.png`) paired with
   color + shape verification of the bottom-center bright-green Return-Home
   button, whose bounding-box center directly yields the tap coordinate.

`available` is True when at least one valid non-flat template is present. When
all templates are missing, unreadable, or flat, detection is disabled (`available`
is False, every check returns False/None) and one warning is logged per instance.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from core.contracts import Corner, Image, Point, ScreenProfile
from vision import config, ui_config
from vision.tools.auto_army import bottom_center

logger = logging.getLogger(__name__)


def top_center(profile: ScreenProfile, x: int, y: int) -> tuple[int, int]:
    """Top-center anchor assembled from ScreenProfile's calibrated corner mappings."""
    left, sy = profile.to_screen((0, y), Corner.TOP_LEFT)
    right, _ = profile.to_screen((profile.reference_size[0], y), Corner.TOP_RIGHT)
    return round((left + right) / 2 + (x - profile.reference_size[0] / 2) * profile.scale), sy


def _load_valid_template(path: Path) -> np.ndarray | None:
    tpl = cv2.imread(str(path), cv2.IMREAD_COLOR) if path.is_file() else None
    # Flat crops produce meaningless normalized correlation scores.
    if tpl is not None and not np.any(np.std(tpl, axis=(0, 1)) > 0):
        return None
    return tpl


class ResultScreenDetector:
    def __init__(
        self,
        template_dir: Path = config.RESULT_TEMPLATE_DIR,
        profile: ScreenProfile | None = None,
    ) -> None:
        self.profile = profile
        tpl_dir = Path(template_dir)
        self._icon_template = _load_valid_template(tpl_dir / config.RESULT_ICON_TEMPLATE)
        self._ribbon_template = _load_valid_template(tpl_dir / config.RESULT_RIBBON_TEMPLATE)
        # Retain legacy attribute alias for backward compatibility.
        self._template = self._icon_template
        if not self.available:
            logger.warning(
                "Result templates unavailable in %s; result detection disabled",
                tpl_dir,
            )

    @property
    def available(self) -> bool:
        return self._icon_template is not None or self._ribbon_template is not None

    @staticmethod
    def search_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
        """Screen-space (x0, y0, x1, y1) of the bottom-center anchored gray-icon search area."""
        x0, y0, x1, y1 = config.RESULT_SEARCH_REGION_REF
        left, top = bottom_center(profile, x0, y0)
        right, bottom = bottom_center(profile, x1, y1)
        return left, top, right, bottom

    @staticmethod
    def ribbon_search_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
        """Screen-space (x0, y0, x1, y1) of the top-center anchored ribbon search area."""
        if config.RESULT_RIBBON_ANCHOR != "TOP_CENTER":
            raise ValueError(f"Unsupported ribbon anchor: {config.RESULT_RIBBON_ANCHOR!r}")
        x0, y0, x1, y1 = config.RESULT_RIBBON_SEARCH_REGION_REF
        left, top = top_center(profile, x0, y0)
        right, bottom = top_center(profile, x1, y1)
        return left, top, right, bottom

    @staticmethod
    def green_button_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
        """Screen-space (x0, y0, x1, y1) of the bottom-center Return-Home button interior."""
        x0, y0, x1, y1 = config.RESULT_GREEN_BTN_REGION_REF
        left, top = bottom_center(profile, x0, y0)
        right, bottom = bottom_center(profile, x1, y1)
        return left, top, right, bottom

    def _resolve_profile(self, img: Image, profile: ScreenProfile | None = None) -> ScreenProfile:
        if (
            not isinstance(img, np.ndarray)
            or img.dtype != np.uint8
            or img.ndim != 3
            or img.shape[2] != 3
            or not img.size
        ):
            raise ValueError("Result detection requires a nonempty BGR uint8 image")
        size = (img.shape[1], img.shape[0])
        resolved = profile or self.profile or ScreenProfile(size)
        if resolved.screen_size != size:
            raise ValueError("Screenshot size differs from ScreenProfile")
        return resolved

    @staticmethod
    def _match_template_in_bounds(
        img: np.ndarray,
        template: np.ndarray | None,
        bounds: tuple[int, int, int, int],
        profile: ScreenProfile,
    ) -> tuple[float, tuple[float, float] | None]:
        if template is None:
            return -1.0, None
        width_px, height_px = profile.screen_size
        x, y, right, bottom = bounds
        rx0 = max(0, x)
        ry0 = max(0, y)
        rx1 = max(0, min(width_px, right))
        ry1 = max(0, min(height_px, bottom))
        region = img[ry0:ry1, rx0:rx1]
        if not region.size:
            return -1.0, None
        best = -1.0
        best_center: tuple[float, float] | None = None
        for scale in profile.template_scales():
            width = max(1, round(template.shape[1] * scale))
            height = max(1, round(template.shape[0] * scale))
            if width > region.shape[1] or height > region.shape[0]:
                continue
            resized = cv2.resize(
                template,
                (width, height),
                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
            )
            if not np.any(np.std(resized, axis=(0, 1)) > 0):
                continue
            scores = cv2.matchTemplate(region, resized, cv2.TM_CCOEFF_NORMED)
            finite_mask = np.isfinite(scores)
            if not np.any(finite_mask):
                continue
            clean = np.where(finite_mask, scores, np.float32(-np.inf))
            _, max_val, _, max_loc = cv2.minMaxLoc(clean)
            if max_val > best:
                best = float(max_val)
                best_center = (rx0 + max_loc[0] + width / 2.0, ry0 + max_loc[1] + height / 2.0)
        return best, best_center

    @classmethod
    def _verify_green_button(
        cls, img: np.ndarray, profile: ScreenProfile
    ) -> tuple[bool, float, Point | None]:
        """Verify color + wide rectangular shape of the bottom-center green Return-Home button."""
        width_px, height_px = profile.screen_size
        x0, y0, x1, y1 = cls.green_button_region(profile)
        rx0 = max(0, x0)
        ry0 = max(0, y0)
        rx1 = max(0, min(width_px, x1))
        ry1 = max(0, min(height_px, y1))
        roi = img[ry0:ry1, rx0:rx1]
        if not roi.size:
            return False, 0.0, None
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, config.RESULT_GREEN_BTN_HSV_LOW, config.RESULT_GREEN_BTN_HSV_HIGH)
        # Relative channel dominance survives screen dimming; the luminance
        # floor only excludes near-black pixels. Keep the wide-shape checks.
        blue, green, red = cv2.split(roi)
        mask[(green <= red) | (green <= blue)] = 0
        fraction = float(np.mean(mask > 0))
        if fraction < config.RESULT_GREEN_BTN_MIN_FRACTION:
            return False, fraction, None
        ys, xs = np.nonzero(mask)
        if not xs.size:
            return False, fraction, None
        xmin, xmax = int(xs.min()), int(xs.max())
        ymin, ymax = int(ys.min()), int(ys.max())
        bbox_w = xmax - xmin + 1
        bbox_h = ymax - ymin + 1
        min_span = config.RESULT_GREEN_BTN_MIN_SPAN_FRACTION
        if (
            bbox_w < roi.shape[1] * min_span
            or bbox_h < roi.shape[0] * min_span
            or bbox_w <= bbox_h
        ):
            return False, 0.0, None
        bx = max(0, min(width_px - 1, round(rx0 + (xmin + xmax) / 2.0)))
        by = max(0, min(height_px - 1, round(ry0 + (ymin + ymax) / 2.0)))
        return True, fraction, (bx, by)

    def observe(self, img: Image, profile: ScreenProfile | None = None) -> tuple[float, Point | None]:
        """Return (best_score, green_return_home_center_or_None) across enabled result paths."""
        if not self.available:
            return -1.0, None
        resolved_profile = self._resolve_profile(img, profile=profile)
        width_px, height_px = resolved_profile.screen_size

        passing: list[tuple[float, Point]] = []
        raw_scores: list[float] = []

        if self._icon_template is not None:
            icon_score, icon_center = self._match_template_in_bounds(
                img,
                self._icon_template,
                self.search_region(resolved_profile),
                resolved_profile,
            )
            raw_scores.append(icon_score)
            if icon_score >= config.RESULT_MATCH_THRESHOLD and icon_center is not None:
                dx_ref, dy_ref = ui_config.RESULT_RETURN_HOME_OFFSET_REF
                bx = round(icon_center[0] + dx_ref * resolved_profile.scale)
                by = round(icon_center[1] + dy_ref * resolved_profile.scale)
                icon_pos = (max(0, min(width_px - 1, bx)), max(0, min(height_px - 1, by)))
                passing.append((icon_score, icon_pos))

        if self._ribbon_template is not None:
            ribbon_score, ribbon_center = self._match_template_in_bounds(
                img,
                self._ribbon_template,
                self.ribbon_search_region(resolved_profile),
                resolved_profile,
            )
            if ribbon_score >= config.RESULT_RIBBON_MATCH_THRESHOLD and ribbon_center is not None:
                green_ok, green_cap, green_pos = self._verify_green_button(img, resolved_profile)
                if green_ok and green_pos is not None:
                    raw_scores.append(ribbon_score)
                    passing.append((ribbon_score, green_pos))
                else:
                    # Ribbon without bottom-center green button fails verification.
                    raw_scores.append(min(ribbon_score, green_cap))
            else:
                raw_scores.append(ribbon_score)

        if passing:
            best_score, best_pos = max(passing, key=lambda item: item[0])
            return best_score, best_pos

        return (max(raw_scores) if raw_scores else -1.0), None

    def best_score(self, img: Image) -> float:
        """Highest verified result-screen score over template_scales(); -1.0 if disabled."""
        score, _ = self.observe(img)
        return score

    def is_result_screen(self, img: Image) -> bool:
        if not self.available:
            return False
        _, pos = self.observe(img)
        return pos is not None

    def return_home_button_pos(self, img: Image) -> Point | None:
        """Center of the green Return-Home ('Ke Beranda') button, or None."""
        _, pos = self.observe(img)
        return pos

    def detect(self, img: Image) -> tuple[bool, Point | None]:
        """Return (is_result_screen, return_home_button_pos)."""
        pos = self.return_home_button_pos(img)
        return pos is not None, pos
