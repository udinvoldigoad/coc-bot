"""Runtime regressions using only existing real screenshot fixtures."""

import gc
import json
import weakref
from collections import Counter

import cv2
import pytest

from core.contracts import BBox, Detection, ScreenProfile
from vision import Vision, config
from vision.buildings import BuildingMatcher
from vision.matching import TemplateMatcher
from vision.tools.crop_templates import read_image


EXPECTED_ARMY = {
    "dragon": 9, "pekka": 2, "wall_breaker": 5,
    "barbarian_king": 1, "archer_queen": 1,
    "clone": 2, "haste": 1, "lightning": 4,
}
BASES = sorted((config.FIXTURE_DIR / "bases").glob("*.png"))


@pytest.fixture(scope="module")
def runtime_vision():
    return Vision()


def assert_army(army):
    assert [s.name for s in army] == list(EXPECTED_ARMY)
    assert {s.name: s.count for s in army} == EXPECTED_ARMY
    assert all(s.ready and s.ability_ready is None for s in army)


def test_army_fixture_coverage_is_present():
    assert len(BASES) == 52


@pytest.mark.parametrize("path", BASES, ids=lambda p: p.stem)
def test_all_real_bases_have_complete_ready_army(path, runtime_vision):
    assert_army(runtime_vision.detect_army(read_image(path)))


@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_army_without_card_contours_uses_profile(scale, monkeypatch):
    image = read_image(config.FIXTURE_DIR / "bases/base_003.png")
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    vision = Vision(profile=ScreenProfile(image.shape[1::-1]))
    baseline = vision.detect_army(image)
    monkeypatch.setattr(vision, "_cards", lambda *args: [])
    army = vision.detect_army(image)
    if scale == 1:
        assert_army(army)
    else:
        # Downsampling makes the dragon's digit unreadable even with contours;
        # fallback must preserve that conservative count/readiness decision.
        assert [s.name for s in army] == list(EXPECTED_ARMY)
        assert [(s.count, s.ready) for s in army] == [(s.count, s.ready) for s in baseline]
    for slot, left in zip(army, config.AUTO_SLOT_LEFTS):
        assert (left * scale <= slot.slot_pos[0] <=
                (left + config.AUTO_SLOT_WIDTH) * scale)
        assert config.ARMY_TOP * scale <= slot.slot_pos[1] < image.shape[0]


def test_fallback_still_checks_count_color_and_column_duplicates(monkeypatch):
    image = read_image(config.FIXTURE_DIR / "bases/base_030.png")
    vision = Vision()
    monkeypatch.setattr(vision, "_cards", lambda *args: [])
    find = vision.matcher.find

    def duplicate_icons_without_count(*args, **kwargs):
        if args[2] == {"count_digit"}:
            return []
        found = find(*args, **kwargs)
        template, detection = found[0]
        cx, cy = detection.bbox.center
        # A competing small crop in the same column survives icon-level NMS.
        duplicate = Detection(detection.label, BBox(cx, cy, 10, 10), .86)
        return found + [(template, duplicate)]

    monkeypatch.setattr(vision.matcher, "find", duplicate_icons_without_count)
    monkeypatch.setattr(config, "READY_SATURATION", 256)
    army = vision.detect_army(image)
    assert [s.name for s in army] == list(EXPECTED_ARMY)
    assert all(not s.ready for s in army)
    assert all(s.count == (1 if s.kind == "hero" else 0) for s in army)


def test_runtime_matcher_scopes_preserve_building_approval():
    matcher = TemplateMatcher()
    assert len(matcher.templates) == 24
    assert not {"town_hall", "defense"} & {t.category for t in matcher.templates}
    buildings = BuildingMatcher(config.TEMPLATE_DIR)
    assert Counter(r["label"] for r in buildings.records) == {"AirDefense": 18, "TownHall": 5}


@pytest.mark.parametrize("catalog", [config.MANIFEST_NAME, config.LABELS_NAME])
def test_general_matcher_never_loads_auto_buildings(tmp_path, catalog):
    # No image is needed: even a globally approved, unsigned building record
    # must be excluded before general-purpose image loading/matching.
    (tmp_path / catalog).write_text(json.dumps({"approved": True, "templates": [{
        "name": "unsigned", "path": "absent.png", "origin": "auto_buildings",
        "approved": True, "category": "defense", "label": "AirDefense",
    }]}))
    assert TemplateMatcher(tmp_path).templates == []


def test_building_pool_reused_and_released_after_matching():
    image = read_image(config.FIXTURE_DIR / "bases/base_001.png")
    matcher = BuildingMatcher(config.TEMPLATE_DIR)
    pool = matcher._pool
    profile = ScreenProfile(image.shape[1::-1])
    first = matcher.find(image, profile, (1200, 480))
    assert matcher.find(image, profile, (1200, 480)) == first
    assert matcher._pool is pool
    cleanup = matcher._cleanup
    reference = weakref.ref(matcher)
    del matcher
    gc.collect()
    assert reference() is None
    assert not cleanup.alive
    with pytest.raises(RuntimeError, match="shutdown"):
        pool.submit(lambda: None)
    # Joining here also proves cleanup lets all native work finish safely.
    pool.shutdown(wait=True)
