"""Flexible 2-layer army-bar detection and 0-9 count-digit fallback tests.

Uses real screenshots from tests/fixtures/ and optional local live captures.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.contracts import BBox, Corner, ScreenProfile
from vision import Vision, config
from vision.army_generic import artwork_ready, card_ready
from vision.tools.crop_templates import read_image

EXPECTED_ARMY = [
    ("dragon", "troop", 9),
    ("pekka", "troop", 2),
    ("wall_breaker", "troop", 5),
    ("barbarian_king", "hero", 1),
    ("archer_queen", "hero", 1),
    ("clone", "spell", 2),
    ("haste", "spell", 1),
    ("lightning", "spell", 4),
]
BASES = sorted((config.FIXTURE_DIR / "bases").glob("*.png"))
BASES_ZOOMED = sorted((config.FIXTURE_DIR / "bases_zoomed").glob("*.png"))
ARMY_CATEGORIES = {"troop", "spell", "hero", "siege", "clan_castle"}


@pytest.fixture(scope="module")
def runtime_vision() -> Vision:
    return Vision()


@pytest.fixture(scope="module")
def base_001():
    return read_image(config.FIXTURE_DIR / "bases" / "base_001.png")


def _subset_template_dir(
    tmp_path: Path,
    *,
    exclude_army_labels: set[str] = frozenset(),
    keep_only_army_labels: set[str] | None = None,
    exclude_count_digits: set[str] = frozenset(),
    include_loot_digits: bool = True,
) -> Path:
    """Build an approved subset template directory backed by real template crops."""
    src = config.TEMPLATE_DIR
    catalog = json.loads((src / config.LABELS_NAME).read_text(encoding="utf-8"))
    kept = []
    for record in catalog["templates"]:
        if record.get("origin") == "auto_buildings" or record.get("approved") is not True:
            continue
        category = record["category"]
        label = record["label"]
        if category in ARMY_CATEGORIES:
            if keep_only_army_labels is not None and label not in keep_only_army_labels:
                continue
            if label in exclude_army_labels:
                continue
        elif category == "count_digit":
            if label in exclude_count_digits:
                continue
        elif category == "loot_digit":
            if not include_loot_digits:
                continue
        else:
            continue

        rel = Path(record["path"])
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, dest)
        kept.append(record)

    (tmp_path / config.LABELS_NAME).write_text(
        json.dumps({"version": catalog.get("version", 1), "approved": True, "templates": kept}, indent=2),
        encoding="utf-8",
    )
    return tmp_path


@pytest.mark.parametrize("path", BASES, ids=lambda p: p.stem)
def test_zero_regression_on_all_52_bases(path, runtime_vision):
    army = runtime_vision.detect_army(read_image(path))
    assert [(s.name, s.kind, s.count) for s in army] == EXPECTED_ARMY
    assert all(s.ready and s.ability_ready is None for s in army)


@pytest.mark.parametrize("path", BASES_ZOOMED, ids=lambda p: p.stem)
def test_zero_regression_on_all_6_zoomed_bases(path, runtime_vision):
    army = runtime_vision.detect_army(read_image(path))
    assert [(s.name, s.kind, s.count) for s in army] == EXPECTED_ARMY
    assert all(s.ready and s.ability_ready is None for s in army)


def test_read_count_falls_back_to_loot_digit_when_count_digit_missing(base_001, tmp_path):
    subset = _subset_template_dir(tmp_path, exclude_count_digits={"9", "4", "5"})
    vision = Vision(subset)
    profile = ScreenProfile(base_001.shape[1::-1])
    region = vision._army_region(profile)
    # Dragon x9 (slot 1), Wall Breaker x5 (slot 3), Lightning x4 (slot 8) must still read via loot_digit.
    assert vision._read_count(base_001, profile, BBox(425, region.y, 128, config.ARMY_COUNT_HEIGHT)) == 9
    assert vision._read_count(base_001, profile, BBox(701, region.y, 128, config.ARMY_COUNT_HEIGHT)) == 5
    assert vision._read_count(base_001, profile, BBox(1425, region.y, 128, config.ARMY_COUNT_HEIGHT)) == 4
    army = vision.detect_army(base_001)
    assert [(s.name, s.kind, s.count) for s in army] == EXPECTED_ARMY
    assert all(s.ready for s in army)


def test_read_count_returns_none_without_any_digit_templates(base_001, tmp_path):
    vision = Vision(tmp_path)
    profile = ScreenProfile(base_001.shape[1::-1])
    region = vision._army_region(profile)
    assert vision._read_count(base_001, profile, BBox(425, region.y, 128, config.ARMY_COUNT_HEIGHT)) is None


def test_ablation_missing_troops_detected_as_unknown_troops(base_001, tmp_path):
    subset = _subset_template_dir(tmp_path, exclude_army_labels={"dragon", "wall_breaker"})
    army = Vision(subset).detect_army(base_001)
    assert [(s.name, s.kind, s.count) for s in army] == [
        ("unknown_troop_1", "troop", 9),
        ("pekka", "troop", 2),
        ("unknown_troop_2", "troop", 5),
        ("barbarian_king", "hero", 1),
        ("archer_queen", "hero", 1),
        ("clone", "spell", 2),
        ("haste", "spell", 1),
        ("lightning", "spell", 4),
    ]
    assert all(s.ready and s.ability_ready is None for s in army)


def test_ablation_missing_archer_queen_detected_as_unknown_hero(base_001, tmp_path):
    subset = _subset_template_dir(tmp_path, exclude_army_labels={"archer_queen"})
    army = Vision(subset).detect_army(base_001)
    assert [(s.name, s.kind, s.count) for s in army] == [
        ("dragon", "troop", 9),
        ("pekka", "troop", 2),
        ("wall_breaker", "troop", 5),
        ("barbarian_king", "hero", 1),
        ("unknown_hero_1", "hero", 1),
        ("clone", "spell", 2),
        ("haste", "spell", 1),
        ("lightning", "spell", 4),
    ]
    assert all(s.ready and s.ability_ready is None for s in army)


def test_ablation_missing_both_heroes_detected_in_order(base_001, tmp_path):
    subset = _subset_template_dir(tmp_path, exclude_army_labels={"barbarian_king", "archer_queen"})
    army = Vision(subset).detect_army(base_001)
    assert [(s.name, s.kind, s.count) for s in army] == [
        ("dragon", "troop", 9),
        ("pekka", "troop", 2),
        ("wall_breaker", "troop", 5),
        ("unknown_hero_1", "hero", 1),
        ("unknown_hero_2", "hero", 1),
        ("clone", "spell", 2),
        ("haste", "spell", 1),
        ("lightning", "spell", 4),
    ]
    assert all(s.ready and s.ability_ready is None for s in army)


def test_ablation_missing_spells_detected_as_unknown_spells(base_001, tmp_path):
    subset = _subset_template_dir(tmp_path, exclude_army_labels={"lightning", "clone"})
    army = Vision(subset).detect_army(base_001)
    assert [(s.name, s.kind, s.count) for s in army] == [
        ("dragon", "troop", 9),
        ("pekka", "troop", 2),
        ("wall_breaker", "troop", 5),
        ("barbarian_king", "hero", 1),
        ("archer_queen", "hero", 1),
        ("unknown_spell_1", "spell", 2),
        ("haste", "spell", 1),
        ("unknown_spell_2", "spell", 4),
    ]
    assert all(s.ready and s.ability_ready is None for s in army)


def test_ablation_only_unmatched_single_template_discovers_all_8_slots(base_001, tmp_path):
    # Keep only 'yeti' (not present on base_001) so Layer 1 matches 0 slots
    # and Layer 2 must discover every filled slot while ignoring all 3 dashed slots.
    subset = _subset_template_dir(tmp_path, keep_only_army_labels={"yeti"})
    army = Vision(subset).detect_army(base_001)
    assert [(s.name, s.kind, s.count) for s in army] == [
        ("unknown_troop_1", "troop", 9),
        ("unknown_troop_2", "troop", 2),
        ("unknown_troop_3", "troop", 5),
        ("unknown_hero_1", "hero", 1),
        ("unknown_hero_2", "hero", 1),
        ("unknown_spell_1", "spell", 2),
        ("unknown_spell_2", "spell", 1),
        ("unknown_spell_3", "spell", 4),
    ]
    assert all(s.ready and s.ability_ready is None for s in army)


@pytest.mark.parametrize("size", [(1600, 720), (1200, 540)])
def test_ablation_multiscale_preserves_all_8_slots(base_001, tmp_path, size):
    subset = _subset_template_dir(tmp_path, exclude_army_labels={"dragon", "archer_queen", "lightning"})
    scaled = cv2.resize(base_001, size, interpolation=cv2.INTER_AREA)
    army = Vision(subset).detect_army(scaled)
    assert [(s.name, s.kind, s.count) for s in army] == [
        ("unknown_troop_1", "troop", 9),
        ("pekka", "troop", 2),
        ("wall_breaker", "troop", 5),
        ("barbarian_king", "hero", 1),
        ("unknown_hero_1", "hero", 1),
        ("clone", "spell", 2),
        ("haste", "spell", 1),
        ("unknown_spell_1", "spell", 4),
    ]
    assert all(s.ready and s.ability_ready is None for s in army)


def test_ablation_unreadable_unknown_troop_not_misclassified_as_hero(base_001, tmp_path):
    subset = _subset_template_dir(tmp_path, exclude_army_labels={"dragon"}, exclude_count_digits={"9"})
    catalog_path = subset / config.LABELS_NAME
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog["templates"] = [
        r for r in catalog["templates"] if not (r["category"] == "loot_digit" and r["label"] == "9")
    ]
    catalog_path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")

    vision = Vision(subset)
    army = vision.detect_army(base_001)
    assert len(army) == 8
    assert army[0].name == "unknown_troop_1"
    assert army[0].kind == "troop"
    assert army[0].count == 0
    assert not army[0].ready
    assert any("tidak terbaca" in msg for msg in vision.diagnostics)


def test_layer2_disabled_when_no_army_templates_exist(base_001, tmp_path):
    subset = _subset_template_dir(tmp_path, keep_only_army_labels=set())
    vision = Vision(subset)
    assert vision.detect_army(base_001) == []
    assert vision.diagnostics


@pytest.mark.parametrize("size", [(1600, 720), (2400, 1080)])
def test_result_victory_screen_returns_zero_slots(runtime_vision, size):
    image = read_image(config.FIXTURE_DIR / "results" / "result_victory_001.jpg")
    if image.shape[1::-1] != size:
        image = cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)
    assert runtime_vision.detect_army(image) == []


LOCAL_UPLOADS = Path(r"D:\Orca-Project\Clash-of-Clans-AutoPilot\integration\debug_out\user_uploads")


@pytest.mark.parametrize("name", ["live4_run2_001.png", "live4_haze_001.png"])
def test_half_scale_miner_count_never_returns_truncated_ready_slot(runtime_vision, name):
    path = LOCAL_UPLOADS / name
    if not path.is_file():
        pytest.skip("Optional local live capture unavailable")
    image = cv2.resize(read_image(path), (1200, 540), interpolation=cv2.INTER_AREA)
    army = runtime_vision.detect_army(image)
    miners = [s for s in army if s.name == "unknown_troop_2"]
    assert len(miners) == 1, army
    miner = miners[0]
    assert (miner.count, miner.ready) in {(18, True), (0, False)}, miner


def test_native_loot_completeness_preserves_snow_rejection():
    # Exercise every readable real loot row, including removing the first/last
    # glyph's template. The remaining matches must never become a shorter value.
    vision = Vision()
    templates = vision.matcher.templates
    readable = dict.fromkeys(config.LOOT_REGIONS, 0)
    ablations = 0
    try:
        for path in BASES:
            image = read_image(path)
            profile = vision._profile(image)
            for name, bounds in config.LOOT_REGIONS.items():
                region = vision._region(profile, bounds, Corner.TOP_LEFT)
                value = vision._number(image, profile, region, "loot_digit")
                if value is None:
                    continue
                readable[name] += 1
                for missing in set(str(value)):
                    vision.matcher.templates = [
                        t for t in templates
                        if not (t.category == "loot_digit" and t.label == missing)
                    ]
                    assert vision._number(image, profile, region, "loot_digit") is None, (path.name, name, missing)
                    ablations += 1
                    vision.matcher.templates = templates
    finally:
        vision.matcher.templates = templates
    assert readable["gold"] >= 51
    assert readable["elixir"] == readable["dark_elixir"] == 52
    assert ablations >= 650


@pytest.mark.parametrize("name,spell_counts", [
    ("live4_haze_001.png", [3, 2, 1, 1]),
    ("live_farm1_001.png", [3, 2, 1, 1]),
    ("live4_run2_001.png", [3, 2, 1]),
])
def test_optional_live_cloud_fade_and_wide_deck(runtime_vision, name, spell_counts):
    path = LOCAL_UPLOADS / name
    if not path.is_file():
        pytest.skip("Optional local live capture unavailable")
    army = runtime_vision.detect_army(read_image(path))
    assert [(s.name, s.kind, s.count) for s in army] == [
        ("yeti", "troop", 30),
        ("unknown_troop_1", "troop", 5),
        ("wall_breaker", "troop", 6),
        ("unknown_troop_2", "troop", 18),
        ("unknown_troop_3", "troop", 10),
        ("unknown_cc_1", "clan_castle", 1),
        ("barbarian_king", "hero", 1),
        ("archer_queen", "hero", 1),
        *[(f"unknown_spell_{i}", "spell", count) for i, count in enumerate(spell_counts, 1)],
    ]
    assert all(s.ready and s.ability_ready is None for s in army)


@pytest.mark.parametrize("name", [
    "result_victory_001.jpg", "result_defeat_001.jpg", "home_attack_btn_001.jpg",
    "home_village_001.png", "attack_menu_001.jpg", "army_confirm_001.png",
])
def test_optional_local_negative_screen(runtime_vision, name):
    path = LOCAL_UPLOADS / name
    if not path.is_file():
        pytest.skip("Optional local negative capture unavailable")
    assert runtime_vision.detect_army(read_image(path)) == []


@pytest.mark.parametrize("saturation", [0, 10])
def test_depleted_artwork_stays_unready(base_001, saturation):
    # Desaturate a real screenshot to exercise the depleted-card condition.
    hsv = cv2.cvtColor(base_001, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = np.minimum(hsv[:, :, 1], saturation)
    depleted = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    profile = ScreenProfile(base_001.shape[1::-1])
    assert not artwork_ready(depleted[940:1016, 432:546])
    assert not card_ready(depleted, profile, BBox(425, 899, 128, 168))


@pytest.mark.parametrize("value", [0, 20])
def test_empty_dark_buffer_returns_zero_slots(runtime_vision, base_001, value):
    assert runtime_vision.detect_army(np.full_like(base_001, value)) == []
