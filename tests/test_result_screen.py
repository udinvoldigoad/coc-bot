from pathlib import Path

import cv2
import pytest

from vision.result_screen import ResultScreenDetector


FIXTURES = Path(__file__).parent / "fixtures"


def screenshots(directory):
    return sorted(p for p in directory.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})


BASES = screenshots(FIXTURES / "bases")
RESULTS = screenshots(FIXTURES / "results")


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


@pytest.mark.parametrize("path", BASES, ids=lambda p: p.name)
def test_base_is_not_a_result_screen(path):
    image = cv2.imread(str(path))
    assert image is not None
    assert ResultScreenDetector().is_result_screen(image) is False


@pytest.mark.skipif(not RESULTS, reason="butuh screenshot layar hasil asli")
def test_real_result_screens():
    detector = ResultScreenDetector()
    assert detector.available, "Crop ikon asli sesuai vision/templates/result/README.md"
    for path in RESULTS:
        image = cv2.imread(str(path))
        assert image is not None, str(path)
        assert detector.is_result_screen(image), str(path)
