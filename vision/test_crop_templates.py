"""Crop tests use actual committed screenshots, never generated images."""

import json

import numpy as np
import pytest

from vision import config
from vision.tools.crop_templates import read_image, save_template, select_roi


@pytest.fixture
def screenshot():
    source = config.FIXTURE_DIR / "bases" / "base_001.png"
    assert source.exists(), "Tambahkan screenshot asli ke tests/fixtures/bases/."
    return source, read_image(source)


def test_crop_preserves_real_pixels_and_provenance(screenshot, tmp_path):
    source, image = screenshot
    roi = (445, 950, 80, 65)
    target = save_template(image, source, roi, "dragon_v1", "troop", "dragon", tmp_path)
    np.testing.assert_array_equal(read_image(target), image[950:1015, 445:525])
    record = json.loads((tmp_path / config.MANIFEST_NAME).read_text())["templates"][0]
    assert record["roi"] == list(roi)
    assert record["source_size"] == [2400, 1080]
    assert record["category"] == "troop"
    assert record["source"] == "tests/fixtures/bases/base_001.png"


def test_crop_refuses_overwrite(screenshot, tmp_path):
    source, image = screenshot
    args = (image, source, (445, 950, 80, 65), "dragon_v1", "troop", "dragon", tmp_path)
    save_template(*args)
    with pytest.raises(FileExistsError):
        save_template(*args)
    assert len(json.loads((tmp_path / config.MANIFEST_NAME).read_text())["templates"]) == 1


@pytest.mark.parametrize("name,category,label,roi", [
    ("../escape", "troop", "dragon", (1, 1, 10, 10)),
    ("digit", "loot_digit", "12", (1, 1, 10, 10)),
    ("digit", "count_digit", "", (1, 1, 10, 10)),
    ("icon", "troop", "dragon", (2390, 1, 20, 10)),
    ("icon", "troop", "dragon", (1, 1, 0, 10)),
])
def test_invalid_crop_is_rejected(screenshot, tmp_path, name, category, label, roi):
    source, image = screenshot
    with pytest.raises(ValueError):
        save_template(image, source, roi, name, category, label, tmp_path)
    assert not list(tmp_path.iterdir())


def test_interactive_selection_maps_display_to_original_pixels(screenshot, monkeypatch):
    _, image = screenshot
    calls = []

    def choose(title, display, **kwargs):
        calls.append((display.shape, kwargs))
        return 200, 100, 100, 50

    monkeypatch.setattr("vision.tools.crop_templates.cv2.selectROI", choose)
    monkeypatch.setattr("vision.tools.crop_templates.cv2.destroyAllWindows", lambda: None)
    assert select_roi(image) == (300, 150, 150, 75)
    assert calls == [((720, 1600, 3), {"showCrosshair": True, "fromCenter": False})]


def test_region_selection_preserves_offset_and_cancel(screenshot, monkeypatch):
    _, image = screenshot
    monkeypatch.setattr("vision.tools.crop_templates.cv2.selectROI", lambda *a, **kw: (10, 20, 30, 40))
    monkeypatch.setattr("vision.tools.crop_templates.cv2.destroyAllWindows", lambda: None)
    assert select_roi(image, (420, 890, 1140, 185)) == (430, 910, 30, 40)
    monkeypatch.setattr("vision.tools.crop_templates.cv2.selectROI", lambda *a, **kw: (0, 0, 0, 0))
    assert select_roi(image) is None
