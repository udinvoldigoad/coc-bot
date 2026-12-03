"""Real-fixture regression tests. No screenshots are synthesized."""

import json

import cv2
import pytest

from core.contracts import BBox, Corner, Detection, ScreenProfile
from vision import Vision, config
from vision.matching import TemplateMatcher, nms
from vision.tools.crop_templates import read_image, save_template
from vision.tools.debug_overlay import main as overlay_main


@pytest.fixture
def source_image():
    source = config.FIXTURE_DIR / "bases" / "base_001.png"
    assert source.exists(), "Tambahkan screenshot asli tests/fixtures/bases/base_001.png."
    return source, read_image(source)


@pytest.fixture
def army_templates(source_image, tmp_path):
    source, image = source_image
    save_template(image, source, (445, 950, 80, 65), "dragon", "troop", "dragon", tmp_path)
    # The rightmost 9 in the first slot's x9 header, including its outline.
    save_template(image, source, (521, 901, 25, 32), "count9", "count_digit", "9", tmp_path)
    return tmp_path


def test_multiscale_matching_and_nms_on_actual_army(source_image, army_templates):
    _, image = source_image
    matcher = TemplateMatcher(army_templates)
    matches = matcher.find(image, ScreenProfile((2400, 1080)), {"troop"}, BBox(350, 890, 1700, 185))
    assert len(matches) == 1
    assert matches[0][1].bbox == BBox(445, 950, 80, 65)
    assert matches[0][1].confidence > .99
    # Resize the actual screenshot, preserving genuine image content.
    small = cv2.resize(image, (1200, 540), interpolation=cv2.INTER_AREA)
    matches = matcher.find(small, ScreenProfile((1200, 540)), {"troop"}, BBox(175, 445, 850, 93))
    assert len(matches) == 1
    assert abs(matches[0][1].bbox.center[0] - 242) <= 2


def test_nms_competing_variants(source_image, army_templates):
    _, image = source_image
    matches = TemplateMatcher(army_templates).find(image, ScreenProfile((2400, 1080)), {"troop"})
    detection = matches[0][1]
    b = detection.bbox
    duplicate = Detection("different_skin", BBox(b.x + 1, b.y, b.w, b.h), .9)
    assert nms([duplicate, detection]) == [detection]


def test_army_count_and_click_position(source_image, army_templates):
    _, image = source_image
    vision = Vision(army_templates)
    army = vision.detect_army(image)
    assert len(army) == 1
    assert army[0].name == "dragon"
    assert army[0].kind == "troop"
    assert army[0].count == 9
    assert army[0].ready
    assert 425 <= army[0].slot_pos[0] <= 553
    assert 899 <= army[0].slot_pos[1] <= 1067
    assert army[0].ability_ready is None


def test_unreadable_count_disables_slot(source_image, tmp_path):
    source, image = source_image
    save_template(image, source, (445, 950, 80, 65), "dragon", "troop", "dragon", tmp_path)
    vision = Vision(tmp_path)
    slot, = vision.detect_army(image)
    assert slot.count == 0 and not slot.ready
    assert any("tidak terbaca" in message for message in vision.diagnostics)


def test_missing_templates_report_unknown(source_image, tmp_path):
    _, image = source_image
    vision = Vision(tmp_path)
    assert vision.detect_army(image) == []
    assert vision.diagnostics
    base = vision.analyze_base(image)
    assert base.town_hall is None
    assert base.defenses == []
    assert base.loot.gold == 0
    assert any("belum diketahui" in msg for msg in vision.diagnostics)


def test_loot_digits_from_real_gold_region(source_image, tmp_path):
    source, image = source_image
    # Explicit manual labels from base_001's visible gold value 180 829.
    for label, roi in [
        ("1", (192, 138, 13, 26)), ("8", (203, 138, 24, 26)),
        ("0", (225, 139, 25, 26)), ("2", (280, 137, 20, 27)),
        ("9", (298, 138, 22, 27)),
    ]:
        save_template(image, source, roi, f"gold_{label}", "loot_digit", label, tmp_path)
    vision = Vision(tmp_path)
    profile = ScreenProfile((2400, 1080))
    region = vision._region(profile, config.LOOT_REGIONS["gold"], Corner.TOP_LEFT)
    assert vision._number(image, profile, region, "loot_digit") == 180829
    # Removing one glyph template must not silently turn 180829 into 18089.
    manifest_path = tmp_path / config.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text())
    manifest["templates"] = [t for t in manifest["templates"] if t["label"] != "2"]
    manifest_path.write_text(json.dumps(manifest))
    assert Vision(tmp_path)._number(image, profile, region, "loot_digit") is None


def test_town_hall_and_defense_are_deferred_even_with_templates(source_image, tmp_path):
    source, image = source_image
    save_template(image, source, (1147, 455, 109, 103), "th9", "town_hall", "TownHall", tmp_path)
    save_template(image, source, (1025, 453, 67, 69), "xbow", "defense", "XBow", tmp_path)
    base = Vision(tmp_path).analyze_base(image)
    assert base.town_hall is None
    assert base.defenses == []


def test_profile_mismatch_rejected(source_image, tmp_path):
    _, image = source_image
    with pytest.raises(ValueError, match="ScreenProfile"):
        Vision(tmp_path, ScreenProfile((1200, 540))).analyze_base(image)


@pytest.mark.parametrize("source", sorted((config.FIXTURE_DIR / "bases").glob("*.png")), ids=lambda p: p.stem)
def test_real_base_boundary_outputs(source, tmp_path):
    image = read_image(source)
    base = Vision(tmp_path).analyze_base(image)
    assert base.screen_size == (image.shape[1], image.shape[0])
    assert type(base.zoom_ok) is bool
    assert base.zoom_ok, f"False negative pada fixture zoom maksimal: {source.name}"
    assert type(base.hidden_bottom) is bool
    assert base.hidden_bottom, "Bar army pada fixture 20:9 menutupi ujung bawah."
    assert base.core_center is not None
    assert base.spawn_points
    for sp in base.spawn_points:
        assert 0 <= sp.pos[0] < image.shape[1]
        assert 0 <= sp.pos[1] < config.ARMY_TOP
    assert [sp.id for sp in base.spawn_points] == list(range(len(base.spawn_points)))


@pytest.mark.parametrize("path", sorted((config.FIXTURE_DIR / "bases_zoomed").glob("*.png")), ids=lambda p: p.stem)
def test_zoomed_real_fixtures(path, tmp_path):
    assert Vision(tmp_path).analyze_base(read_image(path)).zoom_ok is False, path.name


def test_zoomed_fixture_set_is_present():
    assert list((config.FIXTURE_DIR / "bases_zoomed").glob("*.png")), "Tambahkan screenshot asli base terzoom."


def test_overlay_writes_image_and_diagnostics(source_image, tmp_path):
    source, image = source_image
    assert overlay_main([str(source), "--out", str(tmp_path), "--templates", str(tmp_path / "empty")]) == 0
    output = tmp_path / "base_001_overlay.png"
    assert read_image(output).shape == image.shape
    report = json.loads(output.with_suffix(".json").read_text())
    assert report["diagnostics"]
    assert report["source"] == str(source)
