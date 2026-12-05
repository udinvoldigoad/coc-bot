"""Language-independent Builder Base UI screen state classifier.

States:
- `bb_home`: `Corner.BOTTOM_LEFT` crossed-axes icon inside the yellow Attack button.
- `bb_attack_menu`: `TOP_CENTER` silver crossed-axes icon on the centered attack modal,
  mapped to the green Find-Now button center (enforcing modal priority
  `bb_result > bb_attack_menu > bb_home` over the dimmed background `bb_home` button).
- `bb_result`: `TOP_CENTER` Battle Machine wooden barrel torso paired with dim-safe
  bottom-center green Return-Home button HSV+shape verification, mapped to
  `bottom_center(profile, 1200, 914)`.
- `bb_scouting`: Stage 1 scouting battlefield (`stage=1`, `action_pos=None`).
- `bb_stage_2_scouting`: Stage 2 scouting battlefield (`stage=2`, `action_pos=None`),
  detected via optional `bb_stage2_banner_icon.png` or calibrated HUD geometry
  (bottom-left red End-Battle pill without bottom-right mid-battle damage box or HV Next button).
- `unknown`: unrecognized screen or active mid-battle (`stage=None`, `action_pos=None`).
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

# Strict modal priority: full-screen result > centered attack modal > background village button.
_MODAL_PRIORITY: tuple[BBScreenState, ...] = ("bb_result", "bb_attack_menu", "bb_home")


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


def _clamp_roi(img: np.ndarray, bounds: tuple[int, int, int, int]) -> np.ndarray:
    height_px, width_px = img.shape[:2]
    x0, y0, x1, y1 = bounds
    rx0 = max(0, x0)
    ry0 = max(0, y0)
    rx1 = max(0, min(width_px, x1))
    ry1 = max(0, min(height_px, y1))
    if rx1 <= rx0 or ry1 <= ry0:
        return img[0:0, 0:0]
    return img[ry0:ry1, rx0:rx1]


def _load_color_template(
    path: Path,
    label: str,
    *,
    required: bool = True,
) -> np.ndarray | None:
    if not path.is_file():
        if required:
            logger.warning(
                "BB UI icon template (%s) unavailable: %s; detection disabled", label, path
            )
        return None
    tpl: np.ndarray | None = None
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


def _has_bb_green_return_button(img: np.ndarray, profile: ScreenProfile) -> bool:
    """Dim-safe HSV + shape verification of the bottom-center green Return-Home button."""
    roi = _clamp_roi(img, _bottom_center_region(profile, ui_config.BB_RESULT_GREEN_BTN_REGION_REF))
    if not roi.size:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        ui_config.BB_RESULT_GREEN_BTN_HSV_LOW,
        ui_config.BB_RESULT_GREEN_BTN_HSV_HIGH,
    )
    blue, green, red = cv2.split(roi)
    mask[(green <= red) | (green <= blue)] = 0
    if float(np.mean(mask > 0)) < ui_config.BB_RESULT_GREEN_BTN_MIN_FRAC:
        return False
    ys, xs = np.nonzero(mask)
    if not xs.size:
        return False
    bbox_w = int(xs.max()) - int(xs.min()) + 1
    bbox_h = int(ys.max()) - int(ys.min()) + 1
    return (
        bbox_w >= roi.shape[1] * ui_config.BB_RESULT_GREEN_BTN_MIN_WIDTH_FRAC
        and bbox_h >= roi.shape[0] * ui_config.BB_RESULT_GREEN_BTN_MIN_HEIGHT_FRAC
        and bbox_w > bbox_h
    )


def _has_bb_red_battle_button(img: np.ndarray, profile: ScreenProfile) -> tuple[bool, float]:
    """Detect the bottom-left red Surrender / End-Battle pill button without reading text."""
    bounds = _corner_region(
        profile, ui_config.BB_BATTLE_RED_BTN_REGION_REF, ui_config.BB_BATTLE_RED_BTN_CORNER
    )
    roi = _clamp_roi(img, bounds)
    if not roi.size:
        return False, 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    blue, green, red = cv2.split(roi)
    red_i = red.astype(np.int16)
    dom = ui_config.BB_BATTLE_RED_DOMINANCE
    mask = (
        ((hue <= ui_config.BB_BATTLE_RED_HUE_LOW_MAX) | (hue >= ui_config.BB_BATTLE_RED_HUE_HIGH_MIN))
        & (sat >= ui_config.BB_BATTLE_RED_MIN_SAT)
        & (val >= ui_config.BB_BATTLE_RED_MIN_VAL)
        & ((red_i - green.astype(np.int16)) >= dom)
        & ((red_i - blue.astype(np.int16)) >= dom)
    )
    red_frac = float(np.mean(mask))
    if red_frac < ui_config.BB_BATTLE_RED_MIN_FRAC:
        return False, red_frac
    _, xs = np.nonzero(mask)
    if not xs.size:
        return False, red_frac
    width_span = (int(xs.max()) - int(xs.min()) + 1) / roi.shape[1]
    return width_span >= ui_config.BB_BATTLE_RED_MIN_WIDTH_FRAC, red_frac


def _damage_panel_stats(img: np.ndarray, profile: ScreenProfile) -> tuple[float, float]:
    """Return `(white_frac, dark_frac)` in the bottom-right mid-battle damage box region."""
    bounds = _corner_region(
        profile, ui_config.BB_DAMAGE_PANEL_REGION_REF, ui_config.BB_DAMAGE_PANEL_CORNER
    )
    roi = _clamp_roi(img, bounds)
    if not roi.size:
        return 0.0, 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    white_mask = (
        (hsv[:, :, 1] <= ui_config.BB_DAMAGE_WHITE_MAX_SAT)
        & (hsv[:, :, 2] >= ui_config.BB_DAMAGE_WHITE_MIN_VAL)
    )
    dark_mask = hsv[:, :, 2] <= ui_config.BB_DAMAGE_DARK_MAX_VAL
    return float(np.mean(white_mask)), float(np.mean(dark_mask))


def _has_hv_orange_next_button(img: np.ndarray, profile: ScreenProfile) -> bool:
    """Veto Home Village scouting screens that carry the bottom-right orange Next button."""
    bounds = _corner_region(
        profile, ui_config.BB_HV_NEXT_BTN_REGION_REF, ui_config.BB_HV_NEXT_BTN_CORNER
    )
    roi = _clamp_roi(img, bounds)
    if not roi.size:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    orange_mask = cv2.inRange(hsv, ui_config.BB_HV_NEXT_HSV_LOW, ui_config.BB_HV_NEXT_HSV_HIGH)
    return float(np.mean(orange_mask > 0)) >= ui_config.BB_HV_NEXT_MAX_FRAC


def _is_bb_mid_battle(img: np.ndarray, profile: ScreenProfile) -> bool:
    """True during active BB mid-battle (bottom-left red button + bottom-right damage panel)."""
    has_red, _ = _has_bb_red_battle_button(img, profile)
    if not has_red:
        return False
    white_frac, dark_frac = _damage_panel_stats(img, profile)
    return (
        white_frac >= ui_config.BB_MID_BATTLE_WHITE_MIN_FRAC
        and dark_frac >= ui_config.BB_DAMAGE_DARK_MIN_FRAC
    )


def _is_bb_stage2_scouting_structural(img: np.ndarray, profile: ScreenProfile) -> bool:
    """True on BB Stage 2 scouting (red End-Battle pill, no damage box, no HV Next button)."""
    has_red, _ = _has_bb_red_battle_button(img, profile)
    if not has_red:
        return False
    white_frac, _ = _damage_panel_stats(img, profile)
    if white_frac >= ui_config.BB_STAGE2_MAX_DAMAGE_WHITE_FRAC:
        return False
    if _has_hv_orange_next_button(img, profile):
        return False
    return True


class BBScreenStateDetector:
    """Multi-scale, language-independent Builder Base UI detector."""

    def __init__(
        self,
        ui_template_dir: Path = ui_config.BB_UI_TEMPLATE_DIR,
        profile: ScreenProfile | None = None,
    ) -> None:
        self.profile = profile
        ui_dir = Path(ui_template_dir)
        self._custom_template_dir = ui_dir.resolve() != ui_config.BB_UI_TEMPLATE_DIR.resolve()
        self._home_template = _load_color_template(
            ui_dir / ui_config.BB_HOME_ATTACK_ICON, "bb_home", required=True
        )
        self._find_now_template = _load_color_template(
            ui_dir / ui_config.BB_FIND_NOW_ICON, "bb_attack_menu", required=True
        )
        self._result_template = _load_color_template(
            ui_dir / ui_config.BB_RESULT_RETURN_ICON, "bb_result", required=True
        )
        self._stage2_template = _load_color_template(
            ui_dir / ui_config.BB_STAGE2_BANNER_ICON, "bb_stage_2_scouting", required=False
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
    def _stage2_structural_enabled(self) -> bool:
        """True when calibrated BB HUD geometry can classify Stage 2 scouting without a banner."""
        return bool(ui_config.BB_UI_CALIBRATED and self.result_available)

    @property
    def stage2_available(self) -> bool:
        """True when optional `bb_stage2_banner_icon.png` or calibrated structural Stage 2 is ready."""
        return self._stage2_template is not None or self._stage2_structural_enabled

    @staticmethod
    def home_search_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
        return _corner_region(profile, ui_config.BB_HOME_SEARCH_REGION_REF, ui_config.BB_HOME_CORNER)

    @staticmethod
    def attack_menu_search_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
        return _top_center_region(profile, ui_config.BB_FIND_NOW_SEARCH_REGION_REF)

    @staticmethod
    def result_search_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
        return _top_center_region(profile, ui_config.BB_RESULT_SEARCH_REGION_REF)

    @staticmethod
    def result_green_button_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
        return _bottom_center_region(profile, ui_config.BB_RESULT_GREEN_BTN_REGION_REF)

    @staticmethod
    def result_action_pos(profile: ScreenProfile) -> Point:
        width_px, height_px = profile.screen_size
        tx_ref, ty_ref = ui_config.BB_RESULT_ACTION_TARGET_REF
        bx, by = bottom_center(profile, tx_ref, ty_ref)
        return (max(0, min(width_px - 1, bx)), max(0, min(height_px - 1, by)))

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
    def _match_template_detail(
        img: np.ndarray,
        profile: ScreenProfile,
        template: np.ndarray | None,
        bounds: tuple[int, int, int, int],
        offset_ref: tuple[int, int] | None,
        threshold: float,
    ) -> tuple[float, Point | None, tuple[int, int, int, int] | None]:
        if template is None:
            return -1.0, None, None
        width_px, height_px = profile.screen_size
        x, y, right, bottom = bounds
        rx0 = max(0, x)
        ry0 = max(0, y)
        rx1 = max(0, min(width_px, right))
        ry1 = max(0, min(height_px, bottom))
        region = img[ry0:ry1, rx0:rx1]
        if not region.size:
            return -1.0, None, None

        best = -1.0
        best_center: tuple[float, float] | None = None
        best_bbox: tuple[int, int, int, int] | None = None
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
                best_bbox = (rx0 + max_loc[0], ry0 + max_loc[1], tw, th)

        if best < threshold or best_center is None or offset_ref is None:
            return best, None, best_bbox
        dx_ref, dy_ref = offset_ref
        bx = max(0, min(width_px - 1, round(best_center[0] + dx_ref * profile.scale)))
        by = max(0, min(height_px - 1, round(best_center[1] + dy_ref * profile.scale)))
        return best, (bx, by), best_bbox

    @classmethod
    def _match_template_in_region(
        cls,
        img: np.ndarray,
        profile: ScreenProfile,
        template: np.ndarray | None,
        bounds: tuple[int, int, int, int],
        offset_ref: tuple[int, int] | None,
        threshold: float,
    ) -> tuple[float, Point | None]:
        score, pos, _ = cls._match_template_detail(
            img, profile, template, bounds, offset_ref, threshold
        )
        return score, pos

    def _evaluate_result(
        self, img: np.ndarray, profile: ScreenProfile
    ) -> tuple[float, Point | None]:
        if self._result_template is None:
            return -1.0, None
        r_score, _ = self._match_template_in_region(
            img,
            profile,
            self._result_template,
            self.result_search_region(profile),
            None,
            ui_config.BB_RESULT_MATCH_THRESHOLD,
        )
        if r_score < ui_config.BB_RESULT_MATCH_THRESHOLD and self._custom_template_dir:
            legacy_score, _ = self._match_template_in_region(
                img,
                profile,
                self._result_template,
                _bottom_center_region(profile, ui_config.BB_RESULT_LEGACY_SEARCH_REGION_REF),
                None,
                ui_config.BB_RESULT_MATCH_THRESHOLD,
            )
            r_score = max(r_score, legacy_score)
        if r_score < ui_config.BB_RESULT_MATCH_THRESHOLD:
            return r_score, None
        if not _has_bb_green_return_button(img, profile):
            return r_score, None
        return r_score, self.result_action_pos(profile)

    def _evaluate_ui_actions(
        self, img: np.ndarray, profile: ScreenProfile
    ) -> dict[BBScreenState, tuple[float, float, Point | None]]:
        r_score, r_pos = self._evaluate_result(img, profile)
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
        best_raw = max(data[0] for data in evaluated.values())

        for state in _MODAL_PRIORITY:
            score, threshold, pos = evaluated[state]
            if score >= threshold and pos is not None:
                return BBScreenObservation(
                    state=state,
                    confidence=float(np.clip(score, 0.0, 1.0)),
                    action_pos=pos,
                    stage=None,
                )

        s2_score = self._stage2_banner_score(img, profile)
        best_raw = max(best_raw, s2_score)
        if scouting_army_fn is not None and bool(scouting_army_fn(img)):
            if _is_bb_mid_battle(img, profile):
                return BBScreenObservation(
                    state="unknown",
                    confidence=float(np.clip(best_raw, 0.0, 1.0)),
                    action_pos=None,
                    stage=None,
                )
            if s2_score >= ui_config.BB_STAGE2_MATCH_THRESHOLD:
                return BBScreenObservation(
                    state="bb_stage_2_scouting",
                    confidence=float(np.clip(s2_score, 0.0, 1.0)),
                    action_pos=None,
                    stage=2,
                )
            if self._stage2_structural_enabled and _is_bb_stage2_scouting_structural(img, profile):
                return BBScreenObservation(
                    state="bb_stage_2_scouting",
                    confidence=1.0,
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
        _, pos = self._evaluate_result(img, profile)
        return pos is not None

    def return_home_button_pos(self, img: Image) -> Point | None:
        """Screen-space tap target for returning from the BB battle-result screen."""
        profile = self._validate_image(img)
        if not self.result_available:
            return None
        _, pos = self._evaluate_result(img, profile)
        return pos
