"""Language-independent battle-result detection by icon matching.

The template is the text-free gray icon button to the right of the green
return-home button (the green button only carries text and is never matched).
The search region is anchored bottom-center through ScreenProfile, like the army
bar, so it follows the centered result dialog on other aspect ratios.

A missing/unreadable/flat template disables detection: available is False and
every call returns False. One warning is logged per detector instance at
construction. Create a new instance after installing the real template.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from core.contracts import Image, Point, ScreenProfile
from vision import config, ui_config
from vision.tools.auto_army import bottom_center

logger = logging.getLogger(__name__)


class ResultScreenDetector:
    def __init__(
        self,
        template_dir: Path = config.RESULT_TEMPLATE_DIR,
        profile: ScreenProfile | None = None,
    ) -> None:
        self.profile = profile
        path = Path(template_dir) / config.RESULT_ICON_TEMPLATE
        self._template = cv2.imread(str(path), cv2.IMREAD_COLOR) if path.is_file() else None
        # Flat crops produce meaningless normalized correlation scores.
        if self._template is not None and not np.any(np.std(self._template, axis=(0, 1)) > 0):
            self._template = None
        if self._template is None:
            logger.warning("Result icon template unavailable: %s; result detection disabled", path)

    @property
    def available(self) -> bool:
        return self._template is not None

    @staticmethod
    def search_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
        """Screen-space (x0, y0, x1, y1) of the bottom-center anchored search area."""
        x0, y0, x1, y1 = config.RESULT_SEARCH_REGION_REF
        left, top = bottom_center(profile, x0, y0)
        right, bottom = bottom_center(profile, x1, y1)
        return left, top, right, bottom

    def _match_icon(
        self, img: Image, profile: ScreenProfile | None = None
    ) -> tuple[float, tuple[float, float] | None, ScreenProfile | None]:
        """Return (best_score, icon_center_xy, profile); (-1.0, None, None) if disabled."""
        if not self.available:
            return -1.0, None, None
        if (not isinstance(img, np.ndarray) or img.dtype != np.uint8
                or img.ndim != 3 or img.shape[2] != 3 or not img.size):
            raise ValueError("Result detection requires a nonempty BGR uint8 image")
        size = (img.shape[1], img.shape[0])
        profile = profile or self.profile or ScreenProfile(size)
        if profile.screen_size != size:
            raise ValueError("Screenshot size differs from ScreenProfile")
        x, y, right, bottom = self.search_region(profile)
        rx0 = max(0, x)
        ry0 = max(0, y)
        rx1 = max(0, min(size[0], right))
        ry1 = max(0, min(size[1], bottom))
        region = img[ry0:ry1, rx0:rx1]
        best = -1.0
        best_center: tuple[float, float] | None = None
        if not region.size:
            return best, None, profile
        template = self._template
        for scale in profile.template_scales():
            width = max(1, round(template.shape[1] * scale))
            height = max(1, round(template.shape[0] * scale))
            if width > region.shape[1] or height > region.shape[0]:
                continue
            resized = cv2.resize(template, (width, height), interpolation=cv2.INTER_AREA
                                 if scale < 1 else cv2.INTER_LINEAR)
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
        return best, best_center, profile

    def best_score(self, img: Image) -> float:
        """Highest TM_CCOEFF_NORMED score over template_scales(); -1.0 if not computable."""
        score, _, _ = self._match_icon(img)
        return score

    def is_result_screen(self, img: Image) -> bool:
        if not self.available:
            return False
        return self.best_score(img) >= config.RESULT_MATCH_THRESHOLD

    def observe(self, img: Image, profile: ScreenProfile | None = None) -> tuple[float, Point | None]:
        """Return (best_score, green_return_home_center_or_None) in a single pass."""
        score, icon_center, resolved_profile = self._match_icon(img, profile=profile)
        if score < config.RESULT_MATCH_THRESHOLD or icon_center is None or resolved_profile is None:
            return score, None
        dx_ref, dy_ref = ui_config.RESULT_RETURN_HOME_OFFSET_REF
        width, height = resolved_profile.screen_size
        bx = round(icon_center[0] + dx_ref * resolved_profile.scale)
        by = round(icon_center[1] + dy_ref * resolved_profile.scale)
        pos = (max(0, min(width - 1, bx)), max(0, min(height - 1, by)))
        return score, pos

    def return_home_button_pos(self, img: Image) -> Point | None:
        """Geometric center of the green Return-Home button to the left of the matched icon."""
        _, pos = self.observe(img)
        return pos

    def detect(self, img: Image) -> tuple[bool, Point | None]:
        """Return (is_result_screen, return_home_button_pos)."""
        pos = self.return_home_button_pos(img)
        return pos is not None, pos
