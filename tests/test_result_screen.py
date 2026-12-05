import hashlib
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.contracts import Corner, ScreenProfile
from vision import config
from vision.result_screen import ResultScreenDetector, top_center


FIXTURES = Path(__file__).parent / "fixtures"
TEMPLATE = config.RESULT_TEMPLATE_DIR / config.RESULT_ICON_TEMPLATE
RIBBON_TEMPLATE = config.RESULT_TEMPLATE_DIR / config.RESULT_RIBBON_TEMPLATE
VICTORY = FIXTURES / "results" / "result_victory_001.jpg"
VICTORY_NO_GRAY = FIXTURES / "results" / "result_victory_002.jpg"
DEFEAT = FIXTURES / "results" / "result_defeat_001.jpg"
VICTORY_SHA256 = "b75b3cce68e8d068b50295393ea102d41bc36f4a15bc56ded3e94568ab106a06"
VICTORY_NO_GRAY_SHA256 = "42100757a0bdca0c2427cae36c1757952632ed0637be7838aa7fdbab2fd65127"
DEFEAT_SHA256 = "602cea0f4c5ba89aae51eed42504be2b9b9e9f181f6c52c5f709b8e17ea88ee2"
TEMPLATE_SHA256 = "641207dd42111b38f8f8dcc529849984190a46b2958d2d5e3c9b3b803815a30f"
RIBBON_TEMPLATE_SHA256 = "cddfd641a6d5fef89e4200ea33e34dc501a62f85738c1804fa8b1d0c87fda2b5"

# Interior bounds of the green Return-Home ("Ke Beranda") button on 1600x720
# real result screenshots (x=718..883, y=588..654; center ~(800.5, 621.0)).
GREEN_BTN_1600_BOUNDS = (718, 588, 883, 654)


def screenshots(directory):
    return sorted(p for p in directory.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})


def _resolve_local_uploads_dir() -> Path | None:
    env_dir = os.environ.get("COCBOT_USER_UPLOADS_DIR")
    if env_dir:
        candidate = Path(env_dir)
        if candidate.is_dir():
            return candidate
    sibling = Path(__file__).resolve().parents[2] / "integration" / "debug_out" / "user_uploads"
    return sibling if sibling.is_dir() else None


BASES = screenshots(FIXTURES / "bases")
BASES_ZOOMED = screenshots(FIXTURES / "bases_zoomed")
RESULTS = screenshots(FIXTURES / "results")


@pytest.fixture(scope="module")
def detector():
    detector = ResultScreenDetector()
    assert detector.available is True
    return detector


@pytest.fixture(scope="module")
def victory():
    image = cv2.imread(str(VICTORY))
    assert image is not None
    assert image.shape == (720, 1600, 3)
    return image


@pytest.fixture(scope="module")
def victory_no_gray():
    image = cv2.imread(str(VICTORY_NO_GRAY))
    assert image is not None
    assert image.shape == (720, 1600, 3)
    return image


@pytest.fixture(scope="module")
def defeat():
    image = cv2.imread(str(DEFEAT))
    assert image is not None
    assert image.shape == (720, 1600, 3)
    return image


def _assert_inside_scaled_green_button(pos, size, shift_x: int = 0):
    assert pos is not None
    scale = size[1] / 720.0
    cx_expected = 800.5 * (size[0] / 1600.0 if shift_x == 0 else 1.0)
    # Use bottom-center geometry: button sits centered around screen_w / 2 + shift_x.
    half_w = (GREEN_BTN_1600_BOUNDS[2] - GREEN_BTN_1600_BOUNDS[0]) / 2.0 * scale
    center_x = size[0] / 2.0 + shift_x
    top_y = GREEN_BTN_1600_BOUNDS[1] * scale
    bot_y = GREEN_BTN_1600_BOUNDS[3] * scale
    # Require landing comfortably inside the inner middle of the green button.
    assert center_x - half_w * 0.6 <= pos[0] <= center_x + half_w * 0.6, (pos, size, shift_x)
    assert top_y + 10 * scale <= pos[1] <= bot_y - 10 * scale, (pos, size, shift_x)
    _ = cx_expected


def test_fixture_and_template_provenance():
    assert hashlib.sha256(VICTORY.read_bytes()).hexdigest() == VICTORY_SHA256
    assert hashlib.sha256(VICTORY_NO_GRAY.read_bytes()).hexdigest() == VICTORY_NO_GRAY_SHA256
    assert hashlib.sha256(DEFEAT.read_bytes()).hexdigest() == DEFEAT_SHA256
    assert hashlib.sha256(TEMPLATE.read_bytes()).hexdigest() == TEMPLATE_SHA256
    assert hashlib.sha256(RIBBON_TEMPLATE.read_bytes()).hexdigest() == RIBBON_TEMPLATE_SHA256
    ribbon = cv2.imread(str(RIBBON_TEMPLATE), cv2.IMREAD_COLOR)
    assert ribbon is not None and ribbon.dtype == np.uint8
    h, w = ribbon.shape[:2]
    assert (w, h) == (135, 120)
    assert 0 < w < 150 and 0 < h < 150


def test_missing_template_is_disabled_and_warns_once(tmp_path, caplog):
    assert BASES, "butuh screenshot base asli"
    image = cv2.imread(str(BASES[0]))
    assert image is not None
    with caplog.at_level("WARNING", logger="vision.result_screen"):
        detector = ResultScreenDetector(template_dir=tmp_path)
        assert detector.available is False
        assert detector.is_result_screen(image) is False
        assert detector.is_result_screen(image) is False
        assert detector.return_home_button_pos(image) is None
        assert detector.detect(image) == (False, None)
    warnings = [r for r in caplog.records if r.name == "vision.result_screen"]
    assert len(warnings) == 1
    assert "detection disabled" in warnings[0].message


def test_single_template_availability_backward_and_forward(tmp_path, victory, victory_no_gray):
    icon_only_dir = tmp_path / "icon_only"
    icon_only_dir.mkdir()
    shutil.copy2(TEMPLATE, icon_only_dir / config.RESULT_ICON_TEMPLATE)
    icon_det = ResultScreenDetector(template_dir=icon_only_dir)
    assert icon_det.available is True
    assert icon_det.is_result_screen(victory) is True
    assert icon_det.is_result_screen(victory_no_gray) is False

    ribbon_only_dir = tmp_path / "ribbon_only"
    ribbon_only_dir.mkdir()
    shutil.copy2(RIBBON_TEMPLATE, ribbon_only_dir / config.RESULT_RIBBON_TEMPLATE)
    ribbon_det = ResultScreenDetector(template_dir=ribbon_only_dir)
    assert ribbon_det.available is True
    assert ribbon_det.is_result_screen(victory) is True
    assert ribbon_det.is_result_screen(victory_no_gray) is True


def test_ribbon_without_green_button_is_rejected(detector):
    base_img = cv2.imread(str(BASES[0]))
    ribbon_img = cv2.imread(str(RIBBON_TEMPLATE))
    assert base_img is not None and ribbon_img is not None
    forged = base_img.copy()
    rh, rw = ribbon_img.shape[:2]
    forged[235:235 + rh, 760:760 + rw] = ribbon_img
    assert detector.is_result_screen(forged) is False
    assert detector.best_score(forged) < config.RESULT_MATCH_THRESHOLD
    assert detector.return_home_button_pos(forged) is None
    assert detector.detect(forged) == (False, None)


def test_installed_template_is_available():
    assert ResultScreenDetector().available is True


def test_search_region_is_bottom_center_anchored():
    # Same reference offset from the screen center on 20:9 and 16:9.
    for size in ((2400, 1080), (1920, 1080), (1600, 720), (1280, 720)):
        profile = ScreenProfile(size)
        x0, y0, x1, y1 = ResultScreenDetector.search_region(profile)
        ref = config.RESULT_SEARCH_REGION_REF
        center = size[0] / 2
        assert x0 == round(center + (ref[0] - 1200) * profile.scale)
        assert x1 == round(center + (ref[2] - 1200) * profile.scale)
        assert y1 == size[1]
        assert 0 <= x0 < x1 <= size[0] and 0 <= y0 < y1


def test_ribbon_search_region_is_top_center_anchored():
    ref = config.RESULT_RIBBON_SEARCH_REGION_REF
    for size in ((2400, 1080), (1920, 1080), (1600, 720), (1280, 720)):
        for insets in ((0, 0, 0, 0), (40, 10, 20, 0)):
            profile = ScreenProfile(size, insets=insets)
            x0, y0, x1, y1 = ResultScreenDetector.ribbon_search_region(profile)
            assert (x0, y0) == top_center(profile, ref[0], ref[1])
            assert (x1, y1) == top_center(profile, ref[2], ref[3])
            left_in, top_in, right_in, _ = insets
            safe_center = (left_in + size[0] - right_in) / 2.0
            assert x0 == round(safe_center + (ref[0] - 1200) * profile.scale)
            assert x1 == round(safe_center + (ref[2] - 1200) * profile.scale)
            assert y0 == round(top_in + ref[1] * profile.scale)
            assert y1 == round(top_in + ref[3] * profile.scale)
            assert 0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]


def test_real_victory_native_1600x720(detector, victory):
    assert detector.is_result_screen(victory)
    pos = detector.return_home_button_pos(victory)
    _assert_inside_scaled_green_button(pos, (1600, 720))
    assert detector.detect(victory) == (True, pos)


def test_real_victory_resized_to_reference(detector, victory):
    image = cv2.resize(victory, (2400, 1080), interpolation=cv2.INTER_CUBIC)
    assert detector.is_result_screen(image)
    pos = detector.return_home_button_pos(image)
    _assert_inside_scaled_green_button(pos, (2400, 1080))


def test_real_victory_no_gray_btn_native_and_multi_scale(detector, victory_no_gray):
    for size, interp, expected_center in (
        (None, None, (800, 621)),
        ((2400, 1080), cv2.INTER_CUBIC, (1200, 932)),
        ((1200, 540), cv2.INTER_AREA, (600, 466)),
    ):
        image = (
            cv2.resize(victory_no_gray, size, interpolation=interp)
            if size is not None
            else victory_no_gray
        )
        target_size = size or (1600, 720)
        assert detector.is_result_screen(image) is True
        assert detector.best_score(image) >= 0.90
        pos = detector.return_home_button_pos(image)
        assert pos is not None
        _assert_inside_scaled_green_button(pos, target_size)
        assert abs(pos[0] - expected_center[0]) <= 4, (pos, expected_center)
        assert abs(pos[1] - expected_center[1]) <= 4, (pos, expected_center)
        assert detector.detect(image) == (True, pos)


def test_real_defeat_native_1600x720(detector, defeat):
    assert detector.is_result_screen(defeat)
    pos = detector.return_home_button_pos(defeat)
    _assert_inside_scaled_green_button(pos, (1600, 720))
    assert detector.detect(defeat) == (True, pos)


@pytest.mark.parametrize(
    "size,interp",
    [((2400, 1080), cv2.INTER_CUBIC), ((1200, 540), cv2.INTER_AREA)],
    ids=["2400x1080", "1200x540"],
)
def test_real_defeat_multi_resolution(detector, defeat, size, interp):
    image = cv2.resize(defeat, size, interpolation=interp)
    assert detector.is_result_screen(image)
    pos = detector.return_home_button_pos(image)
    _assert_inside_scaled_green_button(pos, size)


@pytest.mark.parametrize("shift_ref", [-150, 150], ids=["shift_-150", "shift_+150"])
@pytest.mark.parametrize("size", [(2400, 1080), (1600, 720)], ids=["2400x1080", "1600x720"])
def test_real_defeat_horizontal_shift_150_ref_px(detector, defeat, size, shift_ref):
    image = (
        cv2.resize(defeat, size, interpolation=cv2.INTER_CUBIC)
        if size != (1600, 720)
        else defeat
    )
    profile = ScreenProfile(size)
    shift_px = round(shift_ref * profile.scale)
    shifted = np.roll(image, shift_px, axis=1)
    assert detector.is_result_screen(shifted)
    pos = detector.return_home_button_pos(shifted)
    _assert_inside_scaled_green_button(pos, size, shift_x=shift_px)


@pytest.mark.parametrize("resize", [False, True], ids=["1280x720", "1920x1080"])
@pytest.mark.parametrize("fixture_name", ["victory", "victory_no_gray", "defeat"])
def test_real_result_16x9_approximation(detector, request, fixture_name, resize):
    # APROKSIMASI, bukan tangkapan 16:9 asli: tepi kiri/kanan screenshot asli 20:9
    # dipotong simetris (tanpa piksel buatan). Mengasumsikan dialog hasil terpusat;
    # perlu dikonfirmasi dengan screenshot dari device 16:9 sungguhan.
    source = request.getfixturevalue(fixture_name)
    image = cv2.resize(source, (2400, 1080), interpolation=cv2.INTER_CUBIC) if resize else source
    width = image.shape[1]
    target = image.shape[0] * 16 // 9
    margin = (width - target) // 2
    cropped = image[:, margin:margin + target]
    assert cropped.shape[1] * 9 == cropped.shape[0] * 16
    assert detector.is_result_screen(cropped)
    pos = detector.return_home_button_pos(cropped)
    _assert_inside_scaled_green_button(pos, (cropped.shape[1], cropped.shape[0]))


@pytest.mark.parametrize("brightness", [1.0, 0.6, 0.55])
def test_all_real_result_screens(detector, brightness):
    assert len(RESULTS) >= 3, "butuh 3 screenshot layar hasil (menang dg/tanpa tombol abu-abu & kalah)"
    for path in RESULTS:
        raw = cv2.imread(str(path))
        assert raw is not None, str(path)
        raw = (raw * brightness).astype(np.uint8)
        for size, interp, expected_center in (
            (None, None, (800, 621)),
            ((2400, 1080), cv2.INTER_CUBIC, (1200, 932)),
            ((1200, 540), cv2.INTER_AREA, (600, 466)),
        ):
            image = cv2.resize(raw, size, interpolation=interp) if size is not None else raw
            assert detector.is_result_screen(image), f"{path.name}@{size}"
            assert detector.best_score(image) >= 0.90, f"{path.name}@{size}"
            pos = detector.return_home_button_pos(image)
            assert pos is not None, f"{path.name}@{size}"
            assert abs(pos[0] - expected_center[0]) <= 4, (path.name, size, pos)
            assert abs(pos[1] - expected_center[1]) <= 4, (path.name, size, pos)


@pytest.mark.parametrize("brightness", [1.0, 0.6, 0.55])
def test_local_result_no_gray_btn_upload_and_ui_negatives(detector, brightness):
    uploads = _resolve_local_uploads_dir()
    if uploads is None:
        pytest.skip("local gitignored user_uploads directory not present")

    no_gray_png = uploads / "result_no_gray_btn_001.png"
    if no_gray_png.is_file():
        img = cv2.imread(str(no_gray_png))
        assert img is not None and img.shape == (1080, 2400, 3)
        img = (img * brightness).astype(np.uint8)
        assert detector.is_result_screen(img) is True
        assert detector.best_score(img) >= 0.95
        pos = detector.return_home_button_pos(img)
        assert pos is not None
        assert abs(pos[0] - 1200) <= 4 and abs(pos[1] - 932) <= 4, pos

    for ui_name in (
        "home_village_001.png",
        "home_attack_btn_001.jpg",
        "attack_menu_001.jpg",
        "attack_menu_revenge_001.png",
        "army_confirm_001.png",
    ):
        ui_path = uploads / ui_name
        if ui_path.is_file():
            ui_img = cv2.imread(str(ui_path))
            assert ui_img is not None
            ui_img = (ui_img * brightness).astype(np.uint8)
            assert detector.is_result_screen(ui_img) is False, ui_name
            assert detector.return_home_button_pos(ui_img) is None, ui_name
            assert detector.best_score(ui_img) < 0.50, ui_name


def test_base_fixtures_present():
    assert len(BASES) == 52
    assert len(BASES_ZOOMED) == 6


@pytest.mark.parametrize("path", BASES + BASES_ZOOMED, ids=lambda p: f"{p.parent.name}/{p.name}")
@pytest.mark.parametrize("brightness", [1.0, 0.6])
def test_base_is_not_a_result_screen(detector, path, brightness):
    image = cv2.imread(str(path))
    assert image is not None
    image = (image * brightness).astype(np.uint8)
    assert detector.is_result_screen(image) is False
    assert detector.return_home_button_pos(image) is None
