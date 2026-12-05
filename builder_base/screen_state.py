"""Language-independent Builder Base UI screen state classifier.

States:
- `bb_home`: `Corner.BOTTOM_LEFT` sword icon inside the yellow Attack button.
- `bb_attack_menu`: `Corner.BOTTOM_RIGHT` icon on the orange Find-Now button.
- `bb_result`: bottom-center anchored text-free result icon mapped to the Return button.
- `bb_scouting`: Stage 1 scouting battlefield (`stage=1`, `action_pos=None`).
- `bb_stage_2_scouting`: Stage 2 scouting battlefield (`stage=2`, `action_pos=None`).
- `unknown`: unrecognized screen (`stage=None`, `action_pos=None`).

When `builder_base/templates/ui/` has no real templates yet, construction logs
one warning per missing template, never crashes, and sets `available` /
`result_available` to `False`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import math
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from core.contracts import Corner, Image, Point, ScreenProfile
from vision.tools.auto_army import bottom_center

from . import ui_config

logger = logging.getLogger(__name__)

BBScreenState = Literal[
    "bb_home",
    "bb_attack_menu",
    "bb_scouting",
    "bb_stage_2_scouting",
    "bb_result",
    "unknown",
]
VALID_BB_SCREEN_STATES: tuple[str, ...] = (
    "bb_home",
    "bb_attack_menu",
    "bb_scouting",
    "bb_stage_2_scouting",
    "bb_result",
    "unknown",
)
ACTION_BB_SCREEN_STATES: tuple[str, ...] = ("bb_home", "bb_attack_menu", "bb_result")
SCOUTING_BB_SCREEN_STATES: tuple[str, ...] = ("bb_scouting", "bb_stage_2_scouting")


@dataclass(frozen=True)
class BBScreenObservation:
    state: BBScreenState
    confidence: float
    action_pos: Point | None = None
    stage: int | None = None

    def __post_init__(self) -> None:
        if self.state not in VALID_BB_SCREEN_STATES:
            raise ValueError(f"Invalid BB screen state: {self.state!r}")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(self.confidence)
            or not 0.0 <= self.confidence <= 1.0
        ):
            raise ValueError(f"confidence must be in 0..1, got {self.confidence!r}")

        if self.state in ACTION_BB_SCREEN_STATES:
            if self.action_pos is None:
                raise ValueError(f"{self.state!r} screen state requires action_pos")
            if self.stage is not None:
                raise ValueError(f"{self.state!r} screen state must have stage=None")
        elif self.state == "bb_scouting":
            if self.action_pos is not None:
                raise ValueError("bb_scouting screen state must have action_pos=None")
            if type(self.stage) is not int or self.stage != 1:
                raise ValueError(f"bb_scouting screen state requires stage=1, got {self.stage!r}")
        elif self.state == "bb_stage_2_scouting":
            if self.action_pos is not None:
                raise ValueError("bb_stage_2_scouting screen state must have action_pos=None")
            if type(self.stage) is not int or self.stage != 2:
                raise ValueError(
                    f"bb_stage_2_scouting screen state requires stage=2, got {self.stage!r}"
                )
        else:
            if self.action_pos is not None:
                raise ValueError("unknown screen state must have action_pos=None")
            if self.stage is not None:
                raise ValueError("unknown screen state must have stage=None")


def top_center(profile: ScreenProfile, x: int, y: int) -> tuple[int, int]:
    """Top-center anchor assembled from ScreenProfile's calibrated top corner mappings."""
    left, sy = profile.to_screen((0, y), Corner.TOP_LEFT)
    right, _ = profile.to_screen((profile.reference_size[0], y), Corner.TOP_RIGHT)
    return round((left + right) / 2 + (x - profile.reference_size[0] / 2) * profile.scale), sy


def _corner_region(
    profile: ScreenProfile,
    ref_bounds: tuple[int, int, int, int],
    corner: Corner,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = ref_bounds
    left, top = profile.to_screen((x0, y0), corner)
    right, bottom = profile.to_screen((x1, y1), corner)
    return left, top, right, bottom


def _bottom_center_region(
    profile: ScreenProfile,
    ref_bounds: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = ref_bounds
    left, top = bottom_center(profile, x0, y0)
    right, bottom = bottom_center(profile, x1, y1)
    return left, top, right, bottom


def _top_center_region(
    profile: ScreenProfile,
    ref_bounds: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = ref_bounds
    left, top = top_center(profile, x0, y0)
    right, bottom = top_center(profile, x1, y1)
    return left, top, right, bottom


def _load_color_template(path: Path, label: str) -> np.ndarray | None:
    tpl: np.ndarray | None = None
    if path.is_file():
        try:
            raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
            tpl = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
        except OSError:
            tpl = None
    if tpl is not None and not np.any(np.std(tpl, axis=(0, 1)) > 0):
        tpl = None
    if tpl is None:
        logger.warning("BB UI icon template (%s) unavailable: %s; detection disabled", label, path)
    return tpl


class BBScreenStateDetector:
    """Multi-scale, language-independent Builder Base UI detector."""

    def __init__(
        self,
        ui_template_dir: Path = ui_config.BB_UI_TEMPLATE_DIR,
        profile: ScreenProfile | None = None,
    ) -> None:
        self.profile = profile
        ui_dir = Path(ui_template_dir)
        self._home_template = _load_color_template(
            ui_dir / ui_config.BB_HOME_ATTACK_ICON, "bb_home"
        )
        self._find_now_template = _load_color_template(
            ui_dir / ui_config.BB_FIND_NOW_ICON, "bb_attack_menu"
        )
        self._result_template = _load_color_template(
            ui_dir / ui_config.BB_RESULT_RETURN_ICON, "bb_result"
        )
        self._stage2_template = _load_color_template(
            ui_dir / ui_config.BB_STAGE2_BANNER_ICON, "bb_stage_2_scouting"
        )

    @property
    def result_available(self) -> bool:
        """True iff `bb_result_return_icon.png` is loaded and non-flat (live-mode gate)."""
        return self._result_template is not None

    @property
    def nav_available(self) -> bool:
        """True iff home, find-now, and result icon templates are all valid (auto-nav gate)."""
        return (
            self._home_template is not None
            and self._find_now_template is not None
            and self._result_template is not None
        )

    @property
    def available(self) -> bool:
        """Alias of `nav_available` for compatibility with `executor.navigation`."""
        return self.nav_available

    @property
    def stage2_available(self) -> bool:
        """True iff `bb_stage2_banner_icon.png` is loaded and non-flat."""
        return self._stage2_template is not None

    @staticmethod
    def home_search_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
        return _corner_region(profile, ui_config.BB_HOME_SEARCH_REGION_REF, ui_config.BB_HOME_CORNER)

    @staticmethod
    def attack_menu_search_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
        return _corner_region(
            profile, ui_config.BB_FIND_NOW_SEARCH_REGION_REF, ui_config.BB_FIND_NOW_CORNER
        )

    @staticmethod
    def result_search_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
        return _bottom_center_region(profile, ui_config.BB_RESULT_SEARCH_REGION_REF)

    @staticmethod
    def stage2_search_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
        return _top_center_region(profile, ui_config.BB_STAGE2_SEARCH_REGION_REF)

    @classmethod
    def search_region(cls, profile: ScreenProfile, state: str) -> tuple[int, int, int, int]:
        if state == "bb_home":
            return cls.home_search_region(profile)
        if state == "bb_attack_menu":
            return cls.attack_menu_search_region(profile)
        if state == "bb_result":
            return cls.result_search_region(profile)
        if state == "bb_stage_2_scouting":
            return cls.stage2_search_region(profile)
        raise ValueError(f"No search region defined for BB state: {state!r}")

    def _validate_image(self, img: Image) -> ScreenProfile:
        if (
            not isinstance(img, np.ndarray)
            or img.dtype != np.uint8
            or img.ndim != 3
            or img.shape[2] != 3
            or not img.size
        ):
            raise ValueError("BB screen state detection requires a nonempty BGR uint8 image")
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
        offset_ref: tuple[int, int] | None,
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
                interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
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

        if best < threshold or best_center is None or offset_ref is None:
            return best, None
        dx_ref, dy_ref = offset_ref
        bx = max(0, min(width_px - 1, round(best_center[0] + dx_ref * profile.scale)))
        by = max(0, min(height_px - 1, round(best_center[1] + dy_ref * profile.scale)))
        return best, (bx, by)

    def _evaluate_ui_actions(
        self, img: np.ndarray, profile: ScreenProfile
    ) -> dict[BBScreenState, tuple[float, float, Point | None]]:
        r_score, r_pos = self._match_template_in_region(
            img,
            profile,
            self._result_template,
            self.result_search_region(profile),
            ui_config.BB_RESULT_ACTION_OFFSET_REF,
            ui_config.BB_RESULT_MATCH_THRESHOLD,
        )
        h_score, h_pos = self._match_template_in_region(
            img,
            profile,
            self._home_template,
            self.home_search_region(profile),
            ui_config.BB_HOME_ACTION_OFFSET_REF,
            ui_config.BB_HOME_MATCH_THRESHOLD,
        )
        a_score, a_pos = self._match_template_in_region(
            img,
            profile,
            self._find_now_template,
            self.attack_menu_search_region(profile),
            ui_config.BB_FIND_NOW_ACTION_OFFSET_REF,
            ui_config.BB_FIND_NOW_MATCH_THRESHOLD,
        )
        return {
            "bb_result": (r_score, ui_config.BB_RESULT_MATCH_THRESHOLD, r_pos),
            "bb_home": (h_score, ui_config.BB_HOME_MATCH_THRESHOLD, h_pos),
            "bb_attack_menu": (a_score, ui_config.BB_FIND_NOW_MATCH_THRESHOLD, a_pos),
        }

    def _stage2_banner_score(self, img: np.ndarray, profile: ScreenProfile) -> float:
        score, _ = self._match_template_in_region(
            img,
            profile,
            self._stage2_template,
            self.stage2_search_region(profile),
            None,
            ui_config.BB_STAGE2_MATCH_THRESHOLD,
        )
        return score

    def scores(self, img: Image) -> dict[str, float]:
        """Raw highest TM_CCOEFF_NORMED score per template-backed BB state."""
        profile = self._validate_image(img)
        evaluated = self._evaluate_ui_actions(img, profile)
        out = {state: data[0] for state, data in evaluated.items()}
        out["bb_stage_2_scouting"] = self._stage2_banner_score(img, profile)
        return out

    def classify(
        self,
        img: Image,
        *,
        scouting_army_fn: Callable[[Image], bool] | None = None,
    ) -> BBScreenObservation:
        """Classify a BGR screenshot into a `BBScreenObservation`."""
        profile = self._validate_image(img)
        evaluated = self._evaluate_ui_actions(img, profile)
        matched: list[tuple[float, float, BBScreenState, Point]] = []
        best_raw = -1.0
        for state, (score, threshold, pos) in evaluated.items():
            best_raw = max(best_raw, score)
            if score >= threshold and pos is not None:
                matched.append((score - threshold, score, state, pos))
        if matched:
            matched.sort(reverse=True)
            _, best_score, best_state, best_pos = matched[0]
            return BBScreenObservation(
                state=best_state,
                confidence=float(np.clip(best_score, 0.0, 1.0)),
                action_pos=best_pos,
                stage=None,
            )

        s2_score = self._stage2_banner_score(img, profile)
        best_raw = max(best_raw, s2_score)
        if scouting_army_fn is not None and bool(scouting_army_fn(img)):
            if s2_score >= ui_config.BB_STAGE2_MATCH_THRESHOLD:
                return BBScreenObservation(
                    state="bb_stage_2_scouting",
                    confidence=float(np.clip(s2_score, 0.0, 1.0)),
                    action_pos=None,
                    stage=2,
                )
            return BBScreenObservation(
                state="bb_scouting",
                confidence=1.0,
                action_pos=None,
                stage=1,
            )

        return BBScreenObservation(
            state="unknown",
            confidence=float(np.clip(best_raw, 0.0, 1.0)),
            action_pos=None,
            stage=None,
        )

    def is_result_screen(self, img: Image) -> bool:
        """Compatible with `executor.state_machine.wait_for_result`."""
        profile = self._validate_image(img)
        if not self.result_available:
            return False
        score, _ = self._match_template_in_region(
            img,
            profile,
            self._result_template,
            self.result_search_region(profile),
            ui_config.BB_RESULT_ACTION_OFFSET_REF,
            ui_config.BB_RESULT_MATCH_THRESHOLD,
        )
        return score >= ui_config.BB_RESULT_MATCH_THRESHOLD

    def return_home_button_pos(self, img: Image) -> Point | None:
        """Screen-space tap target for returning from the BB battle-result screen."""
        profile = self._validate_image(img)
        if not self.result_available:
            return None
        score, pos = self._match_template_in_region(
            img,
            profile,
            self._result_template,
            self.result_search_region(profile),
            ui_config.BB_RESULT_ACTION_OFFSET_REF,
            ui_config.BB_RESULT_MATCH_THRESHOLD,
        )
        return pos if score >= ui_config.BB_RESULT_MATCH_THRESHOLD else None
