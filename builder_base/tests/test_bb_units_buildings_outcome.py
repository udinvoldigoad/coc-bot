"""Real cropped artwork and language-free battle outcomes; private captures optional.

Only tiny approved crops are committed. Private screenshots and review overlays
stay outside the worktree. No synthetic image substitutes for a real fixture.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
import pytest

from builder_base import ui_config
from builder_base.executor import BBExecutor
from builder_base.strategy import BBStrategy
from builder_base.vision import BBVision
from core.contracts import ScreenProfile
from core.fakes import FakeDevice
from vision import config
from vision.result_outcome import BattleOutcome, read_battle_outcome
from vision.tools.crop_templates import read_image


CAPTURES = Path(os.environ.get("BB_CAPTURES_DIR", "D:/Orca-Project/Clash-of-Clans-AutoPilot/integration/debug_out/user_uploads/bb_captures"))
SIZES = [(1600, 720), (2400, 1080), (1200, 540)]
REAL_ARMIES = {
    "bb_stage1_forest_001.png": (["battle_machine", "boxer_giant", "baby_dragon", "beta_minion", "cannon_cart"], [1, 1, 1, 4, 1]),
    "bb_stage1_forest_002.png": (["battle_machine", "boxer_giant", "sneaky_archer", "beta_minion", "cannon_cart"], [1, 1, 4, 4, 1]),
    "bb_stage1_forest_003.png": (["battle_machine", "boxer_giant", "sneaky_archer", "beta_minion", "cannon_cart"], [1, 1, 4, 4, 1]),
    "bb_stage1_scouting_002.jpg": (["battle_machine", "boxer_giant", "boxer_giant_2", "beta_minion", "cannon_cart"], [1, 1, 1, 4, 1]),
    "bb_stage2_scouting_001.jpg": (["battle_machine", "boxer_giant", "baby_dragon", "beta_minion", "cannon_cart"], [1, 1, 1, 2, 1]),
}


def private_image(filename: str) -> np.ndarray:
    path = CAPTURES / filename
    if not path.is_file():
        pytest.skip(f"Optional private capture absent: {filename}")
    return read_image(path)


@pytest.mark.parametrize("filename,expected", [
    ("result_victory_001.jpg", BattleOutcome(3, 100)),
    ("result_victory_002.jpg", BattleOutcome(2, 72)),
    ("result_defeat_001.jpg", BattleOutcome(0, 0)),
])
@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("brightness", [1.0, .65])
def test_home_outcome_real_results(filename, expected, size, brightness):
    image = cv2.resize(read_image(config.FIXTURE_DIR / "results" / filename), size)
    image = (image * brightness).astype(np.uint8)
    assert read_battle_outcome(image) == expected


@pytest.mark.parametrize("mode", ["home", "builder"])
def test_nonresults_fail_closed(mode):
    assert read_battle_outcome(read_image(config.FIXTURE_DIR / "bases/base_001.png"), mode) == BattleOutcome(None, None)
    assert read_battle_outcome(FakeDevice().screenshot(), mode) == BattleOutcome(None, None)
    assert read_battle_outcome(np.empty((0, 0, 3), np.uint8), mode) == BattleOutcome(None, None)


def test_unreadable_digits_preserve_stars(monkeypatch):
    import vision.result_outcome as module
    monkeypatch.setattr(module, "_digit_templates", lambda: ())
    image = read_image(config.FIXTURE_DIR / "results/result_victory_001.jpg")
    assert read_battle_outcome(image) == BattleOutcome(3, None)


def test_result_profile_validation():
    image = read_image(config.FIXTURE_DIR / "results/result_victory_001.jpg")
    with pytest.raises(ValueError, match="ScreenProfile"):
        read_battle_outcome(image, profile=ScreenProfile((1200, 540)))
    with pytest.raises(ValueError, match="mode"):
        read_battle_outcome(image, mode="invalid")


@pytest.mark.parametrize("relative,limit,labels", [
    ("manifest.json", 100, {"battle_machine", "boxer_giant", "sneaky_archer", "beta_minion", "baby_dragon", "cannon_cart", "bomber"}),
    ("buildings/manifest.json", 110, {"BuilderHall", "Crusher", "AirBombs", "MultiMortar", "Roaster", "Firecrackers"}),
])
def test_template_approval_hashes_and_tiny_dimensions(relative, limit, labels):
    path = ui_config.BB_TEMPLATE_DIR / relative
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["version"] == 1 and manifest["approved"] is True
    assert {r["label"] for r in manifest["templates"]} == labels
    for record in manifest["templates"]:
        crop_path = path.parent / record["path"]
        assert crop_path.resolve().is_relative_to(path.parent.resolve())
        assert record["approved"] is True
        assert hashlib.sha256(crop_path.read_bytes()).hexdigest() == record["sha256"]
        crop = read_image(crop_path)
        assert 0 < crop.shape[0] <= limit and 0 < crop.shape[1] <= limit
        assert crop.std() > 1
    vision = BBVision()
    if relative == "manifest.json":
        assert {t.label for t in vision.bb_unit_matcher.templates} == labels
    else:
        assert {t.label for t in vision._building_templates} == labels
        assert not (path.parent / "airbombs_4.png").exists()
        assert "airbombs_4.png" not in {record["path"] for record in manifest["templates"]}


def test_unit_catalog_hash_mismatch_disables_corrupt_portrait(tmp_path):
    source = ui_config.BB_TEMPLATE_DIR
    shutil.copytree(source / "army", tmp_path / "army")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    manifest["templates"][0]["sha256"] = "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    loaded = BBVision(bb_template_dir=tmp_path).bb_unit_matcher.templates
    assert manifest["templates"][0]["name"] not in {t.name for t in loaded}


def test_default_buildings_have_zero_false_positives_on_all_home_bases():
    vision = BBVision()
    paths = sorted((config.FIXTURE_DIR / "bases").glob("*.png"))
    assert len(paths) >= 52
    for path in paths:
        base = vision.analyze_base(read_image(path))
        assert base.town_hall is None and base.defenses == [], path.name
        assert any("bangunan Builder Base" in message for message in vision.diagnostics), path.name


@pytest.mark.parametrize("filename", list(REAL_ARMIES))
@pytest.mark.parametrize("size", SIZES)
def test_private_real_unit_names_counts_and_dead_cards(filename, size):
    image = cv2.resize(private_image(filename), size)
    army = BBVision().detect_army(image)
    names, counts = REAL_ARMIES[filename]
    assert [slot.name for slot in army] == names
    assert [slot.count for slot in army] == counts
    assert len({slot.name for slot in army}) == len(army)
    assert [slot.kind for slot in army] == ["hero"] + ["troop"] * 4
    assert [slot.ready for slot in army] == ([True, False, True, True, False] if "stage2" in filename else [True] * 5)


def test_private_missing_portraits_keep_generic_fallback(tmp_path):
    image = private_image("bb_stage1_forest_002.png")
    army = BBVision(bb_template_dir=tmp_path).detect_army(image)
    assert [slot.name for slot in army] == ["unknown_hero_1"] + [f"unknown_troop_{i}" for i in range(1, 5)]
    assert [slot.count for slot in army] == [1, 1, 4, 4, 1]


@pytest.mark.parametrize("filename", ["bb_stage1_forest_001.png", "bb_stage1_scouting_002.jpg"])
def test_duplicate_camps_are_both_addressable_by_executor(filename, tmp_path):
    image = private_image(filename)
    vision = BBVision()
    army = vision.detect_army(image)
    base = vision.analyze_base(image)
    plan = BBStrategy(use_llm=False).plan_stage(base, army, stage=1)
    deployed = {a.unit for a in plan.actions if a.type == "deploy"}
    assert deployed == {slot.name for slot in army}
    slots = {slot.name: slot for slot in army}
    for action in plan.actions:
        if action.type == "deploy":
            assert BBExecutor._slot_for_action(action, slots).name == action.unit
    device = FakeDevice(frames=[image])
    assert BBExecutor(debug_out=tmp_path).execute(plan, army, device, dry_run=True, frame=image) == 0
    assert device.taps == []


# Manually reviewed real building centers. A partial artwork template's center
# can differ from the structure center; the tolerance covers that crop offset.
BUILDING_CENTERS = {
    "bb_stage1_forest_001.png": {"BuilderHall": [(1250, 509)], "Crusher": [(1192, 632)], "AirBombs": [(1447, 510)], "MultiMortar": [(1333, 438)], "Firecrackers": [(1049, 497), (1265, 650)]},
    "bb_stage1_forest_002.png": {"BuilderHall": [(1294, 548)], "Crusher": [(592, 410)], "AirBombs": [(625, 652)], "MultiMortar": [(1373, 797)], "Roaster": [(1346, 272)], "Firecrackers": [(495, 484), (1100, 648)]},
    "bb_stage1_forest_003.png": {"BuilderHall": [(1202, 500)], "Crusher": [(1272, 527)], "AirBombs": [(1302, 426)], "Firecrackers": [(1025, 465), (1360, 505)], "MultiMortar": [(1100, 560)]},
    "bb_stage1_scouting_002.jpg": {"BuilderHall": [(1250, 678)], "Crusher": [(1330, 567)], "AirBombs": [(1153, 762)], "MultiMortar": [(1750, 442)], "Firecrackers": [(1245, 560), (1260, 775)]},
    "bb_stage2_scouting_001.jpg": {"Crusher": [(1142, 567)], "Firecrackers": [(1421, 620), (1278, 326)], "Roaster": [(1210, 540)]},
}


@pytest.mark.parametrize("filename", list(BUILDING_CENTERS))
def test_private_buildings_are_on_reviewed_structures(filename):
    image = cv2.resize(private_image(filename), (2400, 1080))
    base = BBVision().analyze_base(image)
    if "stage1" in filename:
        assert base.town_hall is not None
    required = {"AirBombs"} if filename == "bb_stage1_forest_002.png" else {"Crusher"}
    if filename in {"bb_stage1_forest_003.png", "bb_stage1_scouting_002.jpg"}:
        required.add("AirBombs")
    assert required <= {d.label for d in base.defenses}
    # These are the real hammer structures, not the open square Gold Storages
    # previously mislabeled Crusher. Preserve precision even for untemplated levels.
    for detection in ([base.town_hall] if base.town_hall else []) + base.defenses:
        cx, cy = detection.bbox.center
        assert any(abs(cx-x) < 35 and abs(cy-y) < 35 for x, y in BUILDING_CENTERS[filename].get(detection.label, [])), detection


@pytest.mark.parametrize("filename,expected", [
    ("bb_result_stage1_001.jpg", BattleOutcome(2, 56)),
    ("bb_result_stage2_001.jpg", BattleOutcome(3, 124)),
])
@pytest.mark.parametrize("size", SIZES)
def test_private_builder_results(filename, expected, size):
    assert read_battle_outcome(cv2.resize(private_image(filename), size), mode="builder") == expected
