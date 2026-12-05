"""Dedicated Builder Base UI calibration & screen state detector test suite (T49).

Verifies:
1. Calibrated default `BBScreenStateDetector()` gates (`available == nav_available ==
   result_available == stage2_available == True`), zero spurious warnings, and strict
   provenance/size (`<= 150x150` px) + SHA-256 digests of the 3 committed text-free UI icons.
2. Empty `tmp_path` detector disables all gates (`False`) and logs exactly 1 warning per
   missing required template.
3. Zero false positives across ALL 52 Home Village bases, ALL 6 zoomed HV bases, and ALL 3
   HV result fixtures (61 committed HV screenshots total, at 1.0x and 0.6x brightness).
4. Multi-scale (`2400x1080`, `1600x720`, `1200x540`) and 16:9 (`1920x1080`) anchor geometry,
   modal priority (`bb_result > bb_attack_menu > bb_home`), dim-safe green Return-Home check,
   and language-free Stage 1 Scouting vs Mid-Battle vs Stage 2 Scouting classification.
5. Full validation against all 7 real local Builder Base captures when present on disk.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from builder_base import ui_config
from builder_base.screen_state import (
    BBScreenObservation,
    BBScreenStateDetector,
    _bottom_center_region,
    _corner_region,
    _has_bb_green_return_button,
    _is_bb_mid_battle,
    _is_bb_stage2_scouting_structural,
    top_center,
)
from core.contracts import Corner, ScreenProfile
from vision import config as vision_config
from vision.tools.auto_army import bottom_center
from vision.tools.crop_templates import read_image

FIXTURES_DIR = vision_config.FIXTURE_DIR
REPO_ROOT = Path(__file__).resolve().parents[2]

BB_HOME_ICON_PATH = ui_config.BB_UI_TEMPLATE_DIR / ui_config.BB_HOME_ATTACK_ICON
BB_FIND_NOW_ICON_PATH = ui_config.BB_UI_TEMPLATE_DIR / ui_config.BB_FIND_NOW_ICON
BB_RESULT_ICON_PATH = ui_config.BB_UI_TEMPLATE_DIR / ui_config.BB_RESULT_RETURN_ICON

BB_HOME_ICON_SHA256 = "65035d6bccaeef5ec889cb9d26535126636e1008445b65b4be78a1cd1c8c02d3"
BB_FIND_NOW_ICON_SHA256 = "ae934cc409aef6f8154d76e3b8ddbf0805dc29ea54a5eafe56de7e3be0b00784"
BB_RESULT_ICON_SHA256 = "b2107ff82c0241d479381feb0d6b1538e53fe4b832d705af51db9a50fae863b7"


def _screenshots(directory: Path) -> list[Path]:
    return sorted(
        p for p in directory.glob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )


HV_BASES = _screenshots(FIXTURES_DIR / "bases")
HV_BASES_ZOOMED = _screenshots(FIXTURES_DIR / "bases_zoomed")
HV_RESULTS = _screenshots(FIXTURES_DIR / "results")


def _resolve_bb_captures_dir() -> Path | None:
    candidates: list[Path] = []
    env_dir = os.environ.get("COCBOT_BB_CAPTURES_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([
        REPO_ROOT.parent / "integration" / "debug_out" / "user_uploads" / "bb_captures",
        REPO_ROOT / "debug_out" / "user_uploads" / "bb_captures",
        Path(r"D:\Orca-Project\Clash-of-Clans-AutoPilot\integration\debug_out\user_uploads\bb_captures"),
    ])
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


BB_CAPTURES_DIR = _resolve_bb_captures_dir()


@pytest.fixture(scope="module")
def detector() -> BBScreenStateDetector:
    det = BBScreenStateDetector()
    assert det.available is True
    assert det.nav_available is True
    assert det.result_available is True
    assert det.stage2_available is True
    return det


# =====================================================================
# 1. Template provenance, privacy, and gate invariants
# =====================================================================


def test_calibrated_bb_ui_templates_provenance_size_and_privacy(caplog):
    assert ui_config.BB_UI_CALIBRATED is True
    assert ui_config.BB_ABILITY_CALIBRATED is False

    expected = (
        (BB_HOME_ICON_PATH, BB_HOME_ICON_SHA256, (144, 106)),
        (BB_FIND_NOW_ICON_PATH, BB_FIND_NOW_ICON_SHA256, (140, 120)),
        (BB_RESULT_ICON_PATH, BB_RESULT_ICON_SHA256, (140, 135)),
    )
    for path, expected_sha, expected_size in expected:
        assert path.is_file(), f"missing calibrated BB UI template: {path}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha
        img = read_image(path)
        assert img is not None and img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3
        h, w = img.shape[:2]
        assert (w, h) == expected_size
        assert 0 < w <= 150 and 0 < h <= 150
        assert np.any(np.std(img, axis=(0, 1)) > 0)

    # Zero private full screenshots committed in builder_base/ or tests/fixtures/.
    for root in (ui_config.BB_PACKAGE_DIR, FIXTURES_DIR):
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                lower = path.name.lower()
                assert not lower.startswith("bb_home_0"), f"private capture leaked: {path}"
                assert not lower.startswith("bb_attack_menu_0"), f"private capture leaked: {path}"
                assert not lower.startswith("bb_stage"), f"private capture leaked: {path}"
                assert not lower.startswith("bb_result_stage"), f"private capture leaked: {path}"

    # Default construction emits zero warnings.
    with caplog.at_level(logging.WARNING, logger="builder_base.screen_state"):
        det = BBScreenStateDetector()
        assert det.available is True
        assert det.nav_available is True
        assert det.result_available is True
        assert det.stage2_available is True
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_empty_or_corrupt_template_dir_disables_gates_and_warns_once(tmp_path, caplog):
    frame = np.zeros((720, 1600, 3), dtype=np.uint8)
    with caplog.at_level(logging.WARNING, logger="builder_base.screen_state"):
        det = BBScreenStateDetector(ui_template_dir=tmp_path)
        assert det.available is False
        assert det.nav_available is False
        assert det.result_available is False
        assert det.stage2_available is False

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 3
        for required_name in (
            ui_config.BB_HOME_ATTACK_ICON,
            ui_config.BB_FIND_NOW_ICON,
            ui_config.BB_RESULT_RETURN_ICON,
        ):
            assert sum(required_name in r.getMessage() for r in warnings) == 1

        for _ in range(3):
            assert det.classify(frame) == BBScreenObservation("unknown", 0.0, None, None)
            assert det.is_result_screen(frame) is False
            assert det.return_home_button_pos(frame) is None
        assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 3

    # Flat optional stage2 banner file warns and stays disabled.
    caplog.clear()
    flat_png = tmp_path / ui_config.BB_STAGE2_BANNER_ICON
    ok, encoded = cv2.imencode(".png", np.zeros((40, 40, 3), dtype=np.uint8))
    assert ok
    flat_png.write_bytes(encoded.tobytes())
    with caplog.at_level(logging.WARNING, logger="builder_base.screen_state"):
        det2 = BBScreenStateDetector(ui_template_dir=tmp_path)
        assert det2.stage2_available is False
        assert any(ui_config.BB_STAGE2_BANNER_ICON in r.getMessage() for r in caplog.records)


# =====================================================================
# 2. Zero False Positives across ALL 61 Home Village Fixtures
# =====================================================================


def test_all_61_hv_fixtures_present():
    assert len(HV_BASES) == 52
    assert len(HV_BASES_ZOOMED) == 6
    assert len(HV_RESULTS) == 3


@pytest.mark.parametrize(
    "path",
    HV_BASES + HV_BASES_ZOOMED + HV_RESULTS,
    ids=lambda p: f"{p.parent.name}/{p.name}",
)
def test_zero_false_positives_across_all_61_home_village_fixtures(detector, path):
    image = read_image(path)
    assert image is not None

    for brightness in (1.0, 0.6):
        frame = image if brightness == 1.0 else (image * brightness).astype(np.uint8)
        obs = detector.classify(frame)
        assert obs.state == "unknown", f"BB FP {obs} on HV fixture {path} (brightness={brightness})"
        assert obs.action_pos is None
        assert obs.stage is None
        assert detector.is_result_screen(frame) is False
        assert detector.return_home_button_pos(frame) is None

    scores = detector.scores(image)
    assert scores["bb_home"] < 0.55
    assert scores["bb_attack_menu"] < 0.55
    assert scores["bb_result"] < 0.55

    # Even if scouting_army_fn returns True, HV frames must never trigger BB Stage 2 or Mid-Battle.
    profile = ScreenProfile((image.shape[1], image.shape[0]))
    assert _is_bb_stage2_scouting_structural(image, profile) is False
    assert _is_bb_mid_battle(image, profile) is False
    obs_army = detector.classify(image, scouting_army_fn=lambda _: True)
    assert obs_army.state != "bb_stage_2_scouting"
    assert obs_army.state not in ("bb_home", "bb_attack_menu", "bb_result")


# =====================================================================
# 3. Multi-scale, 16:9 geometry, modal priority, and structural rules
# =====================================================================


def test_multi_aspect_anchor_geometry_20_9_and_16_9():
    for size in ((2400, 1080), (1920, 1080), (1600, 720), (1200, 540)):
        for insets in ((0, 0, 0, 0), (36, 0, 24, 0)):
            profile = ScreenProfile(size, insets=insets)

            hx0, hy0, hx1, hy1 = BBScreenStateDetector.search_region(profile, "bb_home")
            assert (hx0, hy0) == profile.to_screen(
                ui_config.BB_HOME_SEARCH_REGION_REF[:2], Corner.BOTTOM_LEFT
            )
            assert (hx1, hy1) == profile.to_screen(
                ui_config.BB_HOME_SEARCH_REGION_REF[2:], Corner.BOTTOM_LEFT
            )
            assert 0 <= hx0 < hx1 <= size[0] and 0 <= hy0 < hy1 <= size[1]

            ax0, ay0, ax1, ay1 = BBScreenStateDetector.search_region(profile, "bb_attack_menu")
            assert (ax0, ay0) == top_center(profile, *ui_config.BB_FIND_NOW_SEARCH_REGION_REF[:2])
            assert (ax1, ay1) == top_center(profile, *ui_config.BB_FIND_NOW_SEARCH_REGION_REF[2:])
            assert 0 <= ax0 < ax1 <= size[0] and 0 <= ay0 < ay1 <= size[1]

            rx0, ry0, rx1, ry1 = BBScreenStateDetector.search_region(profile, "bb_result")
            assert (rx0, ry0) == top_center(profile, *ui_config.BB_RESULT_SEARCH_REGION_REF[:2])
            assert (rx1, ry1) == top_center(profile, *ui_config.BB_RESULT_SEARCH_REGION_REF[2:])
            assert 0 <= rx0 < rx1 <= size[0] and 0 <= ry0 < ry1 <= size[1]

            gx0, gy0, gx1, gy1 = BBScreenStateDetector.result_green_button_region(profile)
            assert (gx0, gy0) == bottom_center(profile, *ui_config.BB_RESULT_GREEN_BTN_REGION_REF[:2])
            assert (gx1, gy1) == bottom_center(profile, *ui_config.BB_RESULT_GREEN_BTN_REGION_REF[2:])
            rpos = BBScreenStateDetector.result_action_pos(profile)
            assert gx0 < rpos[0] < gx1 and gy0 < rpos[1] < gy1


def test_modal_precedence_and_green_button_gate_across_aspect_ratios(detector):
    home_tpl = read_image(BB_HOME_ICON_PATH)
    atk_tpl = read_image(BB_FIND_NOW_ICON_PATH)
    res_tpl = read_image(BB_RESULT_ICON_PATH)

    for size in ((2400, 1080), (1920, 1080), (1600, 720), (1200, 540)):
        profile = ScreenProfile(size)
        canvas = np.full((size[1], size[0], 3), 30, dtype=np.uint8)

        def paste_at(tpl: np.ndarray, ref_xy: tuple[int, int], anchor: str) -> None:
            tw = max(1, round(tpl.shape[1] * profile.scale))
            th = max(1, round(tpl.shape[0] * profile.scale))
            resized = cv2.resize(
                tpl, (tw, th), interpolation=cv2.INTER_AREA if profile.scale < 1.0 else cv2.INTER_LINEAR
            )
            if anchor == "BOTTOM_LEFT":
                px, py = profile.to_screen(ref_xy, Corner.BOTTOM_LEFT)
            else:
                px, py = top_center(profile, *ref_xy)
            canvas[py : py + th, px : px + tw] = resized

        # 1) Place dimmed bb_home icon at bottom-left -> classifies as bb_home.
        paste_at((home_tpl * 0.55).astype(np.uint8), (145, 888), "BOTTOM_LEFT")
        obs_home = detector.classify(canvas)
        assert obs_home.state == "bb_home"
        expected_home = profile.to_screen((217, 965), Corner.BOTTOM_LEFT)
        assert abs(obs_home.action_pos[0] - expected_home[0]) <= 3
        assert abs(obs_home.action_pos[1] - expected_home[1]) <= 3

        # 2) Add bb_attack_menu icon at top-center while dimmed bb_home stays visible ->
        #    bb_attack_menu MUST beat bb_home!
        paste_at(atk_tpl, (565, 148), "TOP_CENTER")
        obs_atk = detector.classify(canvas)
        assert obs_atk.state == "bb_attack_menu"
        expected_atk = top_center(profile, 1664, 711)
        assert abs(obs_atk.action_pos[0] - expected_atk[0]) <= 3
        assert abs(obs_atk.action_pos[1] - expected_atk[1]) <= 3

        # 3) Add bb_result torso WITHOUT green Return-Home button -> must NOT match bb_result!
        paste_at(res_tpl, (520, 380), "TOP_CENTER")
        assert _has_bb_green_return_button(canvas, profile) is False
        assert detector.is_result_screen(canvas) is False
        assert detector.return_home_button_pos(canvas) is None
        assert detector.classify(canvas).state == "bb_attack_menu"

        # 4) Paint dim-safe green Return-Home button (even at 0.55x brightness) ->
        #    bb_result MUST beat bb_attack_menu and bb_home!
        gx0, gy0, gx1, gy1 = _bottom_center_region(profile, (1075, 866, 1325, 962))
        # BGR bright CoC green scaled by 0.55x -> still passes V >= 70, G > R, G > B, H 35..80, S >= 80
        canvas[gy0:gy1, gx0:gx1] = (round(45 * 0.55), round(215 * 0.55), round(95 * 0.55))
        assert _has_bb_green_return_button(canvas, profile) is True
        assert detector.is_result_screen(canvas) is True
        obs_res = detector.classify(canvas)
        assert obs_res.state == "bb_result"
        expected_res = bottom_center(profile, 1200, 914)
        assert obs_res.action_pos == detector.return_home_button_pos(canvas) == expected_res


def test_structural_stage1_vs_midbattle_vs_stage2_disambiguation(detector):
    for size in ((2400, 1080), (1600, 720), (1200, 540), (1920, 1080)):
        profile = ScreenProfile(size)
        frame = np.full((size[1], size[0], 3), (55, 40, 30), dtype=np.uint8)

        # Stage 1 scouting: no red button, no damage panel -> bb_scouting (stage=1)
        obs_s1 = detector.classify(frame, scouting_army_fn=lambda _: True)
        assert obs_s1 == BBScreenObservation("bb_scouting", 1.0, action_pos=None, stage=1)

        # Add bottom-left red pill ("Akhiri Serangan") without damage panel -> bb_stage_2_scouting (stage=2)
        rx0, ry0, rx1, ry1 = _corner_region(
            profile, (125, 716, 335, 784), Corner.BOTTOM_LEFT
        )
        frame[ry0:ry1, rx0:rx1] = (25, 25, 225)  # BGR bright red pill
        obs_s2 = detector.classify(frame, scouting_army_fn=lambda _: True)
        assert obs_s2.state == "bb_stage_2_scouting"
        assert obs_s2.stage == 2
        assert obs_s2.action_pos is None

        # If HV orange "Berikutnya" button is present at bottom-right -> NOT Stage 2!
        frame_hv = frame.copy()
        nx0, ny0, nx1, ny1 = _corner_region(
            profile, (2000, 720, 2290, 835), Corner.BOTTOM_RIGHT
        )
        frame_hv[ny0:ny1, nx0:nx1] = (20, 140, 245)  # BGR bright orange
        assert detector.classify(frame_hv, scouting_army_fn=lambda _: True).state == "bb_scouting"

        # Add bottom-right dark damage box + white percentage glyphs ("Menyerah" + "Total Kerusakan") ->
        # Mid-Battle MUST return unknown (stage=None), NOT bb_scouting and NOT bb_stage_2_scouting!
        dx0, dy0, dx1, dy1 = _corner_region(
            profile, (1985, 742, 2295, 848), Corner.BOTTOM_RIGHT
        )
        frame[dy0:dy1, dx0:dx1] = (32, 24, 18)  # dark box
        wx0 = dx0 + round((dx1 - dx0) * 0.65)
        wx1 = dx0 + round((dx1 - dx0) * 0.92)
        wy0 = dy0 + round((dy1 - dy0) * 0.45)
        wy1 = dy0 + round((dy1 - dy0) * 0.85)
        frame[wy0:wy1, wx0:wx1] = (245, 245, 245)  # crisp white percentage block
        obs_mid = detector.classify(frame, scouting_army_fn=lambda _: True)
        assert obs_mid.state == "unknown"
        assert obs_mid.stage is None
        assert obs_mid.action_pos is None


# =====================================================================
# 4. Real 7 Builder Base Phone Captures (auto-skipped when absent)
# =====================================================================


@pytest.mark.skipif(
    BB_CAPTURES_DIR is None,
    reason="local gitignored bb_captures directory not present on this machine",
)
class TestRealBBCaptures:
    @staticmethod
    def _resize(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        if (img.shape[1], img.shape[0]) == size:
            return img
        interp = cv2.INTER_CUBIC if size[0] > img.shape[1] else cv2.INTER_AREA
        return cv2.resize(img, size, interpolation=interp)

    @pytest.mark.parametrize("target_size", [(2400, 1080), (1600, 720), (1200, 540)])
    def test_real_bb_home_capture(self, detector, target_size):
        assert BB_CAPTURES_DIR is not None
        raw = read_image(BB_CAPTURES_DIR / "bb_home_001.png")
        frame = self._resize(raw, target_size)
        profile = ScreenProfile(target_size)

        obs = detector.classify(frame, scouting_army_fn=lambda _: True)
        scores = detector.scores(frame)
        assert obs.state == "bb_home", (obs, scores)
        assert obs.confidence >= 0.95
        assert obs.stage is None
        assert obs.action_pos is not None

        bx0, by0 = profile.to_screen((121, 870), Corner.BOTTOM_LEFT)
        bx1, by1 = profile.to_screen((315, 1057), Corner.BOTTOM_LEFT)
        assert bx0 < obs.action_pos[0] < bx1
        assert by0 < obs.action_pos[1] < by1
        assert scores["bb_attack_menu"] < 0.50
        assert scores["bb_result"] < 0.55

    @pytest.mark.parametrize("target_size", [(2400, 1080), (1600, 720), (1200, 540)])
    def test_real_bb_attack_menu_beats_dimmed_bb_home(self, detector, target_size):
        assert BB_CAPTURES_DIR is not None
        raw = read_image(BB_CAPTURES_DIR / "bb_attack_menu_001.png")
        frame = self._resize(raw, target_size)
        profile = ScreenProfile(target_size)

        obs = detector.classify(frame, scouting_army_fn=lambda _: True)
        scores = detector.scores(frame)
        # Dimmed yellow Tempur button is visible behind modal, yet bb_attack_menu MUST win!
        assert scores["bb_home"] >= 0.85
        assert obs.state == "bb_attack_menu", (obs, scores)
        assert obs.confidence >= 0.95
        assert obs.stage is None
        assert obs.action_pos is not None

        gx0, gy0 = top_center(profile, 1480, 648)
        gx1, gy1 = top_center(profile, 1850, 774)
        assert gx0 < obs.action_pos[0] < gx1
        assert gy0 < obs.action_pos[1] < gy1
        assert scores["bb_result"] < 0.60

    @pytest.mark.parametrize(
        "filename",
        ["bb_result_stage1_001.jpg", "bb_result_stage2_001.jpg"],
    )
    @pytest.mark.parametrize("target_size", [(1600, 720), (2400, 1080), (1200, 540)])
    @pytest.mark.parametrize("variant", ["normal", "dim_0.6x", "masked_gray_btn"])
    def test_real_bb_result_captures(self, detector, filename, target_size, variant):
        assert BB_CAPTURES_DIR is not None
        raw = read_image(BB_CAPTURES_DIR / filename)
        frame = self._resize(raw, target_size).copy()
        profile = ScreenProfile(target_size)

        if variant == "dim_0.6x":
            frame = (frame.astype(np.float32) * 0.60).astype(np.uint8)
        elif variant == "masked_gray_btn":
            # Mask out the right-hand gray icon button at bottom-center (ref 1350..1535, 855..975).
            mx0, my0, mx1, my1 = _bottom_center_region(profile, (1350, 855, 1535, 975))
            frame[my0:my1, mx0:mx1] = 0

        obs = detector.classify(frame, scouting_army_fn=lambda _: True)
        scores = detector.scores(frame)
        assert obs.state == "bb_result", (filename, variant, obs, scores)
        assert obs.confidence >= 0.95
        assert obs.stage is None
        assert detector.is_result_screen(frame) is True
        pos = detector.return_home_button_pos(frame)
        assert pos is not None and obs.action_pos == pos

        expected = bottom_center(profile, 1200, 914)
        assert abs(pos[0] - expected[0]) <= 3
        assert abs(pos[1] - expected[1]) <= 3
        assert scores["bb_home"] < 0.50
        assert scores["bb_attack_menu"] < 0.50

    @pytest.mark.parametrize("target_size", [(1600, 720), (2400, 1080), (1200, 540)])
    def test_real_bb_stage1_scouting_capture(self, detector, target_size):
        assert BB_CAPTURES_DIR is not None
        raw = read_image(BB_CAPTURES_DIR / "bb_stage1_scouting_002.jpg")
        frame = self._resize(raw, target_size)

        obs = detector.classify(frame, scouting_army_fn=lambda _: True)
        assert obs == BBScreenObservation("bb_scouting", 1.0, action_pos=None, stage=1)
        assert detector.classify(frame, scouting_army_fn=None).state == "unknown"
        assert detector.is_result_screen(frame) is False

    @pytest.mark.parametrize("target_size", [(2400, 1080), (1600, 720), (1200, 540)])
    def test_real_bb_mid_battle_capture_returns_unknown(self, detector, target_size):
        assert BB_CAPTURES_DIR is not None
        raw = read_image(BB_CAPTURES_DIR / "bb_stage1_scouting_001.png")
        frame = self._resize(raw, target_size)

        # Must return unknown even when scouting_army_fn=True so wait_stage_outcome never misfires!
        obs = detector.classify(frame, scouting_army_fn=lambda _: True)
        assert obs.state == "unknown"
        assert obs.stage is None
        assert obs.action_pos is None
        assert detector.classify(frame, scouting_army_fn=None).state == "unknown"
        assert detector.is_result_screen(frame) is False

    @pytest.mark.parametrize("target_size", [(1600, 720), (2400, 1080), (1200, 540)])
    def test_real_bb_stage2_scouting_capture(self, detector, target_size):
        assert BB_CAPTURES_DIR is not None
        raw = read_image(BB_CAPTURES_DIR / "bb_stage2_scouting_001.jpg")
        frame = self._resize(raw, target_size)

        obs = detector.classify(frame, scouting_army_fn=lambda _: True)
        assert obs.state == "bb_stage_2_scouting"
        assert obs.stage == 2
        assert obs.action_pos is None
        assert obs.confidence >= ui_config.BB_STAGE2_MATCH_THRESHOLD
        assert detector.classify(frame, scouting_army_fn=None).state == "unknown"
        assert detector.is_result_screen(frame) is False
