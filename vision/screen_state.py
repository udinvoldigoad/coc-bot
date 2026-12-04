"""Language-independent UI screen state classifier (`result`, `home`, `attack_menu`, `army_confirm`, `unknown`).

All detections rely strictly on text-free icon templates and `ScreenProfile`:
- `result`: bottom-center anchored gray icon via `ResultScreenDetector`; `action_pos`
  is the geometric center of the green Return-Home button to its left.
- `home`: `Corner.BOTTOM_LEFT` anchored sword icon inside the yellow Attack button;
  `action_pos` is the yellow Attack button center.
- `attack_menu`: `Corner.TOP_LEFT` anchored scroll-and-sword icon on the LEFT
  normal-battle card of the Multiplayer modal; `action_pos` is the orange
  Find-a-Match button center on that LEFT card (never Ranked Mode on the right).
- `army_confirm`: `Corner.BOTTOM_RIGHT` anchored crossed-swords icon inside the
  green Attack confirmation button on the Army ("Tentaraku") modal; `action_pos`
  is the geometric center of that green button.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from core.contracts import Corner, Image, Point, ScreenProfile
from vision import config, ui_config
from vision.result_screen import ResultScreenDetector

logger = logging.getLogger(__name__)

ScreenState = Literal["result", "home", "attack_menu", "army_confirm", "unknown"]
VALID_SCREEN_STATES: tuple[str, ...] = ("result", "home", "attack_menu", "army_confirm", "unknown")


@dataclass(frozen=True)
class ScreenObservation:
    state: ScreenState
    confidence: float
    action_pos: Point | None = None

    def __post_init__(self) -> None:
        if self.state not in VALID_SCREEN_STATES:
            raise ValueError(f"Invalid screen state: {self.state!r}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in 0..1, got {self.confidence}")
        if self.state == "unknown" and self.action_pos is not None:
            raise ValueError("unknown screen state must have action_pos=None")
        if self.state != "unknown" and self.action_pos is None:
            raise ValueError(f"{self.state!r} screen state requires action_pos")


def _load_color_template(path: Path, label: str) -> np.ndarray | None:
    tpl = cv2.imread(str(path), cv2.IMREAD_COLOR) if path.is_file() else None
    if tpl is not None and not np.any(np.std(tpl, axis=(0, 1)) > 0):
        tpl = None
    if tpl is None:
        logger.warning("UI icon template (%s) unavailable: %s; detection disabled", label, path)
    return tpl


def _corner_region(
    profile: ScreenProfile,
    ref_bounds: tuple[int, int, int, int],
    corner: Corner,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = ref_bounds
    left, top = profile.to_screen((x0, y0), corner)
    right, bottom = profile.to_screen((x1, y1), corner)
    return left, top, right, bottom


class ScreenStateDetector:
    def __init__(
        self,
        ui_template_dir: Path = ui_config.UI_TEMPLATE_DIR,
        result_template_dir: Path = config.RESULT_TEMPLATE_DIR,
        profile: ScreenProfile | None = None,
        result_detector: ResultScreenDetector | None = None,
    ) -> None:
        self.profile = profile
        ui_dir = Path(ui_template_dir)
        self._home_template = _load_color_template(
            ui_dir / ui_config.HOME_ATTACK_ICON_TEMPLATE, "home"
        )
        self._attack_menu_template = _load_color_template(
            ui_dir / ui_config.ATTACK_MENU_ICON_TEMPLATE, "attack_menu"
        )
        self._army_confirm_template = _load_color_template(
            ui_dir / ui_config.ARMY_CONFIRM_ICON_TEMPLATE, "army_confirm"
        )
        self.result_detector = result_detector or ResultScreenDetector(
            template_dir=result_template_dir,
            profile=profile,
        )

    @property
    def available(self) -> bool:
        return (
            self._home_template is not None
            and self._attack_menu_template is not None
            and self._army_confirm_template is not None
            and self.result_detector.available
        )

    @staticmethod
    def home_search_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
        return _corner_region(profile, ui_config.HOME_SEARCH_REGION_REF, ui_config.HOME_CORNER)

    @staticmethod
    def attack_menu_search_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
        return _corner_region(
            profile, ui_config.ATTACK_MENU_SEARCH_REGION_REF, ui_config.ATTACK_MENU_CORNER
        )

    @staticmethod
    def army_confirm_search_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
        return _corner_region(
            profile, ui_config.ARMY_CONFIRM_SEARCH_REGION_REF, ui_config.ARMY_CONFIRM_CORNER
        )

    @staticmethod
    def result_search_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
        return ResultScreenDetector.search_region(profile)

    @classmethod
    def search_region(cls, profile: ScreenProfile, state: str) -> tuple[int, int, int, int]:
        if state == "home":
            return cls.home_search_region(profile)
        if state == "attack_menu":
            return cls.attack_menu_search_region(profile)
        if state == "army_confirm":
            return cls.army_confirm_search_region(profile)
        if state == "result":
            return cls.result_search_region(profile)
        raise ValueError(f"No search region defined for state: {state!r}")

    def _validate_image(self, img: Image) -> ScreenProfile:
        if (
            not isinstance(img, np.ndarray)
            or img.dtype != np.uint8
            or img.ndim != 3
            or img.shape[2] != 3
            or not img.size
        ):
            raise ValueError("Screen state detection requires a nonempty BGR uint8 image")
        size = (img.shape[1], img.shape[0])
        profile = self.profile or ScreenProfile(size)
        if profile.screen_size != size:
            raise ValueError("Screenshot size differs from ScreenProfile")
        return profile

    @staticmethod
    def _match_template_in_region(
        img: np.ndarray,
        profile: ScreenProfile,
        template: np.ndarray | None,
        bounds: tuple[int, int, int, int],
        offset_ref: tuple[int, int],
        threshold: float,
    ) -> tuple[float, Point | None]:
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
            tw = max(1, round(template.shape[1] * scale))
            th = max(1, round(template.shape[0] * scale))
            if tw > region.shape[1] or th > region.shape[0]:
                continue
            resized = cv2.resize(
                template,
                (tw, th),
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
                best_center = (rx0 + max_loc[0] + tw / 2.0, ry0 + max_loc[1] + th / 2.0)
        if best < threshold or best_center is None:
            return best, None
        dx_ref, dy_ref = offset_ref
        bx = max(0, min(width_px - 1, round(best_center[0] + dx_ref * profile.scale)))
        by = max(0, min(height_px - 1, round(best_center[1] + dy_ref * profile.scale)))
        return best, (bx, by)

    def _evaluate_all(
        self, img: Image
    ) -> dict[ScreenState, tuple[float, float, Point | None]]:
        profile = self._validate_image(img)
        r_score, r_pos = self.result_detector.observe(img, profile=profile)
        h_score, h_pos = self._match_template_in_region(
            img,
            profile,
            self._home_template,
            self.home_search_region(profile),
            ui_config.HOME_ACTION_OFFSET_REF,
            ui_config.HOME_MATCH_THRESHOLD,
        )
        a_score, a_pos = self._match_template_in_region(
            img,
            profile,
            self._attack_menu_template,
            self.attack_menu_search_region(profile),
            ui_config.ATTACK_MENU_ACTION_OFFSET_REF,
            ui_config.ATTACK_MENU_MATCH_THRESHOLD,
        )
        c_score, c_pos = self._match_template_in_region(
            img,
            profile,
            self._army_confirm_template,
            self.army_confirm_search_region(profile),
            ui_config.ARMY_CONFIRM_ACTION_OFFSET_REF,
            ui_config.ARMY_CONFIRM_MATCH_THRESHOLD,
        )
        return {
            "result": (r_score, config.RESULT_MATCH_THRESHOLD, r_pos),
            "home": (h_score, ui_config.HOME_MATCH_THRESHOLD, h_pos),
            "attack_menu": (a_score, ui_config.ATTACK_MENU_MATCH_THRESHOLD, a_pos),
            "army_confirm": (c_score, ui_config.ARMY_CONFIRM_MATCH_THRESHOLD, c_pos),
        }

    def scores(self, img: Image) -> dict[str, float]:
        """Raw highest TM_CCOEFF_NORMED score per UI state (`result`, `home`, `attack_menu`, `army_confirm`)."""
        evaluated = self._evaluate_all(img)
        return {state: data[0] for state, data in evaluated.items()}

    def classify(self, img: Image) -> ScreenObservation:
        """Classify a BGR screenshot into `result`, `home`, `attack_menu`, `army_confirm`, or `unknown`."""
        evaluated = self._evaluate_all(img)
        matched: list[tuple[float, float, ScreenState, Point]] = []
        best_raw = -1.0
        for state, (score, threshold, pos) in evaluated.items():
            best_raw = max(best_raw, score)
            if score >= threshold and pos is not None:
                matched.append((score - threshold, score, state, pos))
        if matched:
            matched.sort(reverse=True)
            _, best_score, best_state, best_pos = matched[0]
            return ScreenObservation(
                state=best_state,
                confidence=float(np.clip(best_score, 0.0, 1.0)),
                action_pos=best_pos,
            )
        return ScreenObservation(
            state="unknown",
            confidence=float(np.clip(best_raw, 0.0, 1.0)),
            action_pos=None,
        )
