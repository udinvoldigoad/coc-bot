"""Language-independent result icon matching, pending real result screenshots.

A missing/unreadable template disables detection: available is False and every
call returns False. One warning is logged per detector instance at construction.
Create a new instance after installing the real template.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from core.contracts import Image, ScreenProfile
from vision import config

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

    def is_result_screen(self, img: Image) -> bool:
        if not self.available:
            return False
        if (not isinstance(img, np.ndarray) or img.dtype != np.uint8
                or img.ndim != 3 or img.shape[2] != 3 or not img.size):
            raise ValueError("Result detection requires a nonempty BGR uint8 image")
        size = (img.shape[1], img.shape[0])
        profile = self.profile or ScreenProfile(size)
        if profile.screen_size != size:
            raise ValueError("Screenshot size differs from ScreenProfile")
        bounds, corner = config.RESULT_SEARCH_REGION_REF
        x, y = profile.to_screen(bounds[:2], corner)
        right, bottom = profile.to_screen(bounds[2:], corner)
        region = img[max(0, y):max(0, min(size[1], bottom)),
                     max(0, x):max(0, min(size[0], right))]
        if not region.size:
            return False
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
            if np.any(np.isfinite(scores) & (scores >= config.RESULT_MATCH_THRESHOLD)):
                return True
        return False
