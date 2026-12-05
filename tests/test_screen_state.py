import hashlib
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.contracts import Corner, ScreenProfile
from vision import config, ui_config
from vision.screen_state import ScreenObservation, ScreenStateDetector


FIXTURES = Path(__file__).parent / "fixtures"
HOME_ICON = ui_config.UI_TEMPLATE_DIR / ui_config.HOME_ATTACK_ICON_TEMPLATE
ATTACK_MENU_ICON = ui_config.UI_TEMPLATE_DIR / ui_config.ATTACK_MENU_ICON_TEMPLATE
ARMY_CONFIRM_ICON = ui_config.UI_TEMPLATE_DIR / ui_config.ARMY_CONFIRM_ICON_TEMPLATE
HOME_ICON_SHA256 = "6a0f0094d932a9c763f516156ffac21aa5e868bc3df91e085b8606fecbf709fc"
ATTACK_MENU_ICON_SHA256 = "2b65f36a1e579970129f1c133dcacb48ef29a0a42856759e6691f29114373801"
ARMY_CONFIRM_ICON_SHA256 = "48e2de96b78cc1545258fb365d5dffcd167c25dd5fe8eee358a9e5e2c71ca5fb"


def _screenshots(directory: Path) -> list[Path]:
    return sorted(p for p in directory.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})


BASES = _screenshots(FIXTURES / "bases")
BASES_ZOOMED = _screenshots(FIXTURES / "bases_zoomed")
RESULTS = _screenshots(FIXTURES / "results")


def _resolve_local_uploads_dir() -> Path | None:
    env_dir = os.environ.get("COCBOT_USER_UPLOADS_DIR")
    if env_dir:
        candidate = Path(env_dir)
        if candidate.is_dir():
            return candidate
    sibling = Path(__file__).resolve().parents[2] / "integration" / "debug_out" / "user_uploads"
    return sibling if sibling.is_dir() else None


@pytest.fixture(scope="module")
def detector() -> ScreenStateDetector:
    det = ScreenStateDetector()
    assert det.available is True
    return det


def test_ui_icon_templates_size_and_provenance():
    for path, expected_sha, max_side in (
        (HOME_ICON, HOME_ICON_SHA256, 150),
        (ATTACK_MENU_ICON, ATTACK_MENU_ICON_SHA256, 150),
        (ARMY_CONFIRM_ICON, ARMY_CONFIRM_ICON_SHA256, 110),
    ):
        assert path.is_file(), f"missing UI template: {path}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        assert img is not None and img.dtype == np.uint8
        h, w = img.shape[:2]
        assert 0 < w < max_side and 0 < h < max_side, (
            f"template {path.name} must be < {max_side}x{max_side} px, got {w}x{h}"
        )


def test_no_private_home_or_attack_menu_screenshots_in_fixtures():
    for path in FIXTURES.rglob("*"):
        if path.is_file():
            lower = path.name.lower()
            assert not lower.startswith("home_"), f"private screenshot in fixtures: {path}"
            assert not lower.startswith("attack_menu"), f"private screenshot in fixtures: {path}"
            assert not lower.startswith("army_confirm"), f"private screenshot in fixtures: {path}"


def test_screen_observation_validation():
    obs = ScreenObservation(state="unknown", confidence=0.25, action_pos=None)
    assert obs.state == "unknown"
    assert obs.action_pos is None

    obs_home = ScreenObservation(state="home", confidence=0.95, action_pos=(218, 952))
    assert obs_home.action_pos == (218, 952)

    obs_confirm = ScreenObservation(state="army_confirm", confidence=0.98, action_pos=(1957, 976))
    assert obs_confirm.state == "army_confirm"
    assert obs_confirm.action_pos == (1957, 976)

    with pytest.raises(ValueError):
        ScreenObservation(state="invalid", confidence=0.5, action_pos=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ScreenObservation(state="unknown", confidence=1.1, action_pos=None)
    with pytest.raises(ValueError):
        ScreenObservation(state="unknown", confidence=-0.1, action_pos=None)
    with pytest.raises(ValueError):
        ScreenObservation(state="unknown", confidence=0.2, action_pos=(10, 10))
    with pytest.raises(ValueError):
        ScreenObservation(state="home", confidence=0.9, action_pos=None)
    with pytest.raises(ValueError):
        ScreenObservation(state="army_confirm", confidence=0.9, action_pos=None)


def test_search_regions_are_corner_anchored():
    for size in ((2400, 1080), (1920, 1080), (1600, 720), (1280, 720)):
        for insets in ((0, 0, 0, 0), (40, 0, 20, 0)):
            profile = ScreenProfile(size, insets=insets)
            hx0, hy0, hx1, hy1 = ScreenStateDetector.search_region(profile, "home")
            assert (hx0, hy0) == profile.to_screen(ui_config.HOME_SEARCH_REGION_REF[:2], Corner.BOTTOM_LEFT)
            assert (hx1, hy1) == profile.to_screen(ui_config.HOME_SEARCH_REGION_REF[2:], Corner.BOTTOM_LEFT)
            assert 0 <= hx0 < hx1 <= size[0] and 0 <= hy0 < hy1 <= size[1]

            ax0, ay0, ax1, ay1 = ScreenStateDetector.search_region(profile, "attack_menu")
            assert (ax0, ay0) == profile.to_screen(ui_config.ATTACK_MENU_SEARCH_REGION_REF[:2], Corner.TOP_LEFT)
            assert (ax1, ay1) == profile.to_screen(ui_config.ATTACK_MENU_SEARCH_REGION_REF[2:], Corner.TOP_LEFT)
            assert 0 <= ax0 < ax1 <= size[0] and 0 <= ay0 < ay1 <= size[1]

            cx0, cy0, cx1, cy1 = ScreenStateDetector.search_region(profile, "army_confirm")
            assert (cx0, cy0) == profile.to_screen(ui_config.ARMY_CONFIRM_SEARCH_REGION_REF[:2], Corner.BOTTOM_RIGHT)
            assert (cx1, cy1) == profile.to_screen(ui_config.ARMY_CONFIRM_SEARCH_REGION_REF[2:], Corner.BOTTOM_RIGHT)
            assert 0 <= cx0 < cx1 <= size[0] and 0 <= cy0 < cy1 <= size[1]

            rx0, ry0, rx1, ry1 = ScreenStateDetector.search_region(profile, "result")
            assert (rx0, ry0, rx1, ry1) == detector_result_region(profile)

    with pytest.raises(ValueError):
        ScreenStateDetector.search_region(ScreenProfile((2400, 1080)), "unknown")


def detector_result_region(profile: ScreenProfile) -> tuple[int, int, int, int]:
    from vision.result_screen import ResultScreenDetector
    return ResultScreenDetector.search_region(profile)


def test_missing_templates_disable_gracefully_and_warn_once(tmp_path, caplog):
    image = np.zeros((720, 1600, 3), dtype=np.uint8)
    with caplog.at_level("WARNING"):
        det = ScreenStateDetector(ui_template_dir=tmp_path, result_template_dir=tmp_path)
        assert det.available is False
        obs = det.classify(image)
        assert obs == ScreenObservation(state="unknown", confidence=0.0, action_pos=None)
        assert det.scores(image) == {
            "result": -1.0,
            "home": -1.0,
            "attack_menu": -1.0,
            "army_confirm": -1.0,
        }
    ui_warnings = [r for r in caplog.records if r.name == "vision.screen_state"]
    res_warnings = [r for r in caplog.records if r.name == "vision.result_screen"]
    assert len(ui_warnings) == 3
    assert len(res_warnings) == 1


def test_invalid_image_or_profile_raises(detector):
    with pytest.raises(ValueError):
        detector.classify(np.zeros((720, 1600), dtype=np.uint8))
    mismatch = ScreenStateDetector(profile=ScreenProfile((2400, 1080)))
    with pytest.raises(ValueError):
        mismatch.classify(np.zeros((720, 1600, 3), dtype=np.uint8))


@pytest.mark.parametrize("path", RESULTS, ids=lambda p: p.name)
@pytest.mark.parametrize(
    "size,interp,expected_center",
    [
        (None, None, (800, 621)),
        ((2400, 1080), cv2.INTER_CUBIC, (1200, 932)),
        ((1200, 540), cv2.INTER_AREA, (600, 466)),
    ],
    ids=["native_1600x720", "2400x1080", "1200x540"],
)
@pytest.mark.parametrize("brightness", [1.0, 0.6])
def test_result_screens_classified_as_result(detector, path, size, interp, expected_center, brightness):
    raw = cv2.imread(str(path))
    assert raw is not None
    image = cv2.resize(raw, size, interpolation=interp) if size is not None else raw
    image = (image * brightness).astype(np.uint8)
    obs = detector.classify(image)
    raw_scores = detector.scores(image)
    assert obs.state == "result"
    assert obs.confidence >= 0.90
    assert obs.action_pos == detector.result_detector.return_home_button_pos(image)
    assert obs.action_pos is not None
    assert abs(obs.action_pos[0] - expected_center[0]) <= 4, obs.action_pos
    assert abs(obs.action_pos[1] - expected_center[1]) <= 4, obs.action_pos
    assert raw_scores["home"] < 0.50
    assert raw_scores["attack_menu"] < 0.50
    assert raw_scores["army_confirm"] < 0.50


@pytest.mark.parametrize("brightness", [1.0, 0.6])
def test_local_result_no_gray_btn_screen(detector, brightness):
    uploads = _resolve_local_uploads_dir()
    if uploads is None:
        pytest.skip("local gitignored user_uploads directory not present")
    res_png = uploads / "result_no_gray_btn_001.png"
    if not res_png.is_file():
        pytest.skip("local result_no_gray_btn_001.png upload not present")

    img_2400 = cv2.imread(str(res_png))
    assert img_2400 is not None and img_2400.shape == (1080, 2400, 3)
    img_2400 = (img_2400 * brightness).astype(np.uint8)
    img_1600 = cv2.resize(img_2400, (1600, 720), interpolation=cv2.INTER_AREA)
    img_1200 = cv2.resize(img_2400, (1200, 540), interpolation=cv2.INTER_AREA)

    for img, expected_center in (
        (img_2400, (1200, 932)),
        (img_1600, (800, 621)),
        (img_1200, (600, 466)),
    ):
        obs = detector.classify(img)
        sc = detector.scores(img)
        assert obs.state == "result", (obs, sc)
        assert obs.confidence >= 0.90, (obs, sc)
        assert obs.action_pos is not None
        assert abs(obs.action_pos[0] - expected_center[0]) <= 4, obs.action_pos
        assert abs(obs.action_pos[1] - expected_center[1]) <= 4, obs.action_pos
        assert sc["home"] < 0.50
        assert sc["attack_menu"] < 0.50
        assert sc["army_confirm"] < 0.50


def test_all_58_enemy_bases_present():
    assert len(BASES) == 52
    assert len(BASES_ZOOMED) == 6
    assert len(RESULTS) >= 3


@pytest.mark.parametrize("path", BASES + BASES_ZOOMED, ids=lambda p: f"{p.parent.name}/{p.name}")
@pytest.mark.parametrize("brightness", [1.0, 0.6])
def test_enemy_base_classified_as_unknown(detector, path, brightness):
    image = cv2.imread(str(path))
    assert image is not None
    image = (image * brightness).astype(np.uint8)
    obs = detector.classify(image)
    assert obs.state == "unknown", f"false positive {obs} on {path}"
    assert obs.action_pos is None


def test_local_home_village_screens(detector):
    uploads = _resolve_local_uploads_dir()
    if uploads is None:
        pytest.skip("local gitignored user_uploads directory not present")
    hv_png = uploads / "home_village_001.png"
    hv_jpg = uploads / "home_attack_btn_001.jpg"
    if not (hv_png.is_file() and hv_jpg.is_file()):
        pytest.skip("local Home Village uploads not present")

    img_2400 = cv2.imread(str(hv_png))
    img_1600 = cv2.imread(str(hv_jpg))
    assert img_2400 is not None and img_2400.shape == (1080, 2400, 3)
    assert img_1600 is not None and img_1600.shape == (720, 1600, 3)
    img_1200 = cv2.resize(img_2400, (1200, 540), interpolation=cv2.INTER_AREA)

    for img, yellow_bounds in (
        (img_2400, (121, 850, 315, 1053)),
        (img_1600, (81, 567, 209, 703)),
        (img_1200, (60, 425, 157, 526)),
    ):
        obs = detector.classify(img)
        sc = detector.scores(img)
        assert obs.state == "home", (obs, sc)
        assert obs.confidence >= ui_config.HOME_MATCH_THRESHOLD
        assert obs.action_pos is not None
        x0, y0, x1, y1 = yellow_bounds
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        half_w, half_h = (x1 - x0) / 2.0, (y1 - y0) / 2.0
        assert abs(obs.action_pos[0] - cx) <= half_w * 0.35, obs.action_pos
        assert abs(obs.action_pos[1] - cy) <= half_h * 0.35, obs.action_pos
        assert sc["result"] < 0.50
        assert sc["attack_menu"] < 0.50
        assert sc["army_confirm"] < 0.50


def _assert_attack_menu_scales(
    detector: ScreenStateDetector,
    img_2400: np.ndarray,
    img_1600: np.ndarray,
    img_1200: np.ndarray,
) -> None:
    # Left card orange Find-a-Match ("Cari Lawan Tanding") button bounds:
    # 2400x1080 -> (171, 736, 603, 867); 1600x720 -> (114, 491, 402, 578);
    # 1200x540 -> (85, 368, 301, 433).
    for img, orange_bounds in (
        (img_2400, (171, 736, 603, 867)),
        (img_1600, (114, 491, 402, 578)),
        (img_1200, (85, 368, 301, 433)),
    ):
        obs = detector.classify(img)
        sc = detector.scores(img)
        assert obs.state == "attack_menu", (obs, sc)
        assert obs.confidence >= 0.90, (obs, sc)
        assert obs.action_pos is not None
        x0, y0, x1, y1 = orange_bounds
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        half_w, half_h = (x1 - x0) / 2.0, (y1 - y0) / 2.0
        assert abs(obs.action_pos[0] - cx) <= half_w * 0.20, obs.action_pos
        assert abs(obs.action_pos[1] - cy) <= half_h * 0.20, obs.action_pos
        # Strictly on the LEFT normal-battle card, never the right Ranked Mode card.
        assert obs.action_pos[0] < img.shape[1] * 0.26, obs.action_pos
        # Modal covers the Home Attack button, so home must not false-positive.
        assert sc["home"] < 0.50
        assert sc["result"] < 0.50
        assert sc["army_confirm"] < 0.50


def test_local_attack_menu_screens(detector):
    uploads = _resolve_local_uploads_dir()
    if uploads is None:
        pytest.skip("local gitignored user_uploads directory not present")
    am_path = uploads / "attack_menu_001.jpg"
    if not am_path.is_file():
        pytest.skip("local Attack Menu upload not present")

    img_1600 = cv2.imread(str(am_path))
    assert img_1600 is not None and img_1600.shape == (720, 1600, 3)
    img_2400 = cv2.resize(img_1600, (2400, 1080), interpolation=cv2.INTER_CUBIC)
    img_1200 = cv2.resize(img_1600, (1200, 540), interpolation=cv2.INTER_AREA)
    _assert_attack_menu_scales(detector, img_2400, img_1600, img_1200)


def test_local_attack_menu_revenge_screens(detector):
    uploads = _resolve_local_uploads_dir()
    if uploads is None:
        pytest.skip("local gitignored user_uploads directory not present")
    rev_path = uploads / "attack_menu_revenge_001.png"
    if not rev_path.is_file():
        pytest.skip("local Attack Menu Revenge upload not present")

    img_2400 = cv2.imread(str(rev_path))
    assert img_2400 is not None and img_2400.shape == (1080, 2400, 3)
    img_1600 = cv2.resize(img_2400, (1600, 720), interpolation=cv2.INTER_AREA)
    img_1200 = cv2.resize(img_2400, (1200, 540), interpolation=cv2.INTER_AREA)
    _assert_attack_menu_scales(detector, img_2400, img_1600, img_1200)


def test_local_army_confirm_screens(detector):
    uploads = _resolve_local_uploads_dir()
    if uploads is None:
        pytest.skip("local gitignored user_uploads directory not present")
    ac_path = uploads / "army_confirm_001.png"
    if not ac_path.is_file():
        pytest.skip("local Army Confirm upload not present")

    img_2400 = cv2.imread(str(ac_path))
    assert img_2400 is not None and img_2400.shape == (1080, 2400, 3)
    img_1600 = cv2.resize(img_2400, (1600, 720), interpolation=cv2.INTER_AREA)
    img_1200 = cv2.resize(img_2400, (1200, 540), interpolation=cv2.INTER_AREA)

    # Bottom-right green Attack confirmation button bounds:
    # 2400x1080 -> (1772, 939, 2142, 1013); 1600x720 -> (1181, 626, 1428, 675);
    # 1200x540 -> (886, 469, 1071, 506).
    for img, green_bounds in (
        (img_2400, (1772, 939, 2142, 1013)),
        (img_1600, (1181, 626, 1428, 675)),
        (img_1200, (886, 469, 1071, 506)),
    ):
        obs = detector.classify(img)
        sc = detector.scores(img)
        assert obs.state == "army_confirm", (obs, sc)
        assert obs.confidence >= 0.90, (obs, sc)
        assert obs.action_pos is not None
        x0, y0, x1, y1 = green_bounds
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        half_w, half_h = (x1 - x0) / 2.0, (y1 - y0) / 2.0
        assert abs(obs.action_pos[0] - cx) <= half_w * 0.15, obs.action_pos
        assert abs(obs.action_pos[1] - cy) <= half_h * 0.15, obs.action_pos
        assert sc["home"] < 0.50
        assert sc["attack_menu"] < 0.50
        assert sc["result"] < 0.50
