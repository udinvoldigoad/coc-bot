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

from core.contracts import Image, ScreenProfile
from vision import config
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

    def best_score(self, img: Image) -> float:
        """Highest TM_CCOEFF_NORMED score over template_scales(); -1.0 if not computable."""
        if not self.available:
            return -1.0
        if (not isinstance(img, np.ndarray) or img.dtype != np.uint8
                or img.ndim != 3 or img.shape[2] != 3 or not img.size):
            raise ValueError("Result detection requires a nonempty BGR uint8 image")
        size = (img.shape[1], img.shape[0])
        profile = self.profile or ScreenProfile(size)
        if profile.screen_size != size:
            raise ValueError("Screenshot size differs from ScreenProfile")
        x, y, right, bottom = self.search_region(profile)
        region = img[max(0, y):max(0, min(size[1], bottom)),
                     max(0, x):max(0, min(size[0], right))]
        best = -1.0
        if not region.size:
            return best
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
            finite = scores[np.isfinite(scores)]
            if finite.size:
                best = max(best, float(finite.max()))
        return best

    def is_result_screen(self, img: Image) -> bool:
        if not self.available:
            return False
        return self.best_score(img) >= config.RESULT_MATCH_THRESHOLD
