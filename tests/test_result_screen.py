import hashlib
from pathlib import Path

import cv2
import pytest

from core.contracts import ScreenProfile
from vision import config
from vision.result_screen import ResultScreenDetector


FIXTURES = Path(__file__).parent / "fixtures"
TEMPLATE = config.RESULT_TEMPLATE_DIR / config.RESULT_ICON_TEMPLATE
VICTORY = FIXTURES / "results" / "result_victory_001.jpg"
VICTORY_SHA256 = "b75b3cce68e8d068b50295393ea102d41bc36f4a15bc56ded3e94568ab106a06"
TEMPLATE_SHA256 = "641207dd42111b38f8f8dcc529849984190a46b2958d2d5e3c9b3b803815a30f"


def screenshots(directory):
    return sorted(p for p in directory.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})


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


def test_fixture_and_template_provenance():
    assert hashlib.sha256(VICTORY.read_bytes()).hexdigest() == VICTORY_SHA256
    assert hashlib.sha256(TEMPLATE.read_bytes()).hexdigest() == TEMPLATE_SHA256


def test_missing_template_is_disabled_and_warns_once(tmp_path, caplog):
    assert BASES, "butuh screenshot base asli"
    image = cv2.imread(str(BASES[0]))
    assert image is not None
    with caplog.at_level("WARNING", logger="vision.result_screen"):
        detector = ResultScreenDetector(template_dir=tmp_path)
        assert detector.available is False
        assert detector.is_result_screen(image) is False
        assert detector.is_result_screen(image) is False
    warnings = [r for r in caplog.records if r.name == "vision.result_screen"]
    assert len(warnings) == 1
    assert "detection disabled" in warnings[0].message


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


def test_real_victory_native_1600x720(detector, victory):
    assert detector.is_result_screen(victory)


def test_real_victory_resized_to_reference(detector, victory):
    image = cv2.resize(victory, (2400, 1080), interpolation=cv2.INTER_CUBIC)
    assert detector.is_result_screen(image)


@pytest.mark.parametrize("resize", [False, True], ids=["1280x720", "1920x1080"])
def test_real_victory_16x9_approximation(detector, victory, resize):
    # APROKSIMASI, bukan tangkapan 16:9 asli: tepi kiri/kanan screenshot asli 20:9
    # dipotong simetris (tanpa piksel buatan). Mengasumsikan dialog hasil terpusat;
    # perlu dikonfirmasi dengan screenshot dari device 16:9 sungguhan.
    image = cv2.resize(victory, (2400, 1080), interpolation=cv2.INTER_CUBIC) if resize else victory
    width = image.shape[1]
    target = image.shape[0] * 16 // 9
    margin = (width - target) // 2
    cropped = image[:, margin:margin + target]
    assert cropped.shape[1] * 9 == cropped.shape[0] * 16
    assert detector.is_result_screen(cropped)


def test_all_real_result_screens(detector):
    assert RESULTS, "butuh screenshot layar hasil asli"
    for path in RESULTS:
        image = cv2.imread(str(path))
        assert image is not None, str(path)
        assert detector.is_result_screen(image), str(path)


def test_base_fixtures_present():
    assert len(BASES) == 52
    assert len(BASES_ZOOMED) == 6


@pytest.mark.parametrize("path", BASES + BASES_ZOOMED, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_base_is_not_a_result_screen(detector, path):
    image = cv2.imread(str(path))
    assert image is not None
    assert detector.is_result_screen(image) is False
