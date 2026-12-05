"""Builder Base Vision, Screen State Detector, and Calibration Helper tests.

Uses ONLY real committed screenshot fixtures from `tests/fixtures/` (`FakeDevice`
is used solely for the black/non-scouting frame contract). Temporary test crops
are written exclusively to `tmp_path`; `builder_base/templates/ui/` remains empty.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
import shutil

import cv2
import numpy as np
import pytest

from builder_base import ui_config
from builder_base.calibrate import crop_ui_template, main as calibrate_main
from builder_base.screen_state import BBScreenObservation, BBScreenStateDetector, top_center
from builder_base.strategy import bb_rule_based_plan
from builder_base.vision import BBVision, detect_ability_ready
from core.contracts import BBox, Loot, ScreenProfile
from core.fakes import FakeDevice
from executor.state_machine import wait_for_result
from vision import config as vision_config
from vision.tools.crop_templates import read_image

FIXTURE_DIR = vision_config.FIXTURE_DIR
BASE_001_PATH = FIXTURE_DIR / "bases" / "base_001.png"
ZOOM_001_PATH = FIXTURE_DIR / "bases_zoomed" / "zoom_001.png"
VICTORY_001_PATH = FIXTURE_DIR / "results" / "result_victory_001.jpg"
DEFEAT_001_PATH = FIXTURE_DIR / "results" / "result_defeat_001.jpg"


@pytest.fixture(scope="module")
def base_001() -> np.ndarray:
    return read_image(BASE_001_PATH)


@pytest.fixture(scope="module")
def bb_scouting_frame(base_001: np.ndarray) -> np.ndarray:
    """In-memory spell-free slice of real `base_001.png` (3 troops + 2 heroes, 0 fake PNGs)."""
    img = base_001.copy()
    img[896:1075, 1135:1565] = base_001[896:1075, 1565:1995]
    return img


@pytest.fixture(scope="module")
def zoom_001() -> np.ndarray:
    return read_image(ZOOM_001_PATH)


@pytest.fixture(scope="module")
def victory_001() -> np.ndarray:
    return read_image(VICTORY_001_PATH)


@pytest.fixture(scope="module")
def defeat_001() -> np.ndarray:
    return read_image(DEFEAT_001_PATH)


# ---------- Calibrated UI templates & ui_config invariants ----------

def test_ui_templates_dir_has_calibrated_pngs_and_flags():
    assert ui_config.BB_UI_CALIBRATED is True
    assert ui_config.BB_ABILITY_CALIBRATED is False
    assert ui_config.BB_UI_MATCH_THRESHOLD == pytest.approx(0.80)
    assert ui_config.BB_UI_TEMPLATE_DIR.is_dir()
    committed_names = sorted(p.name for p in ui_config.BB_UI_TEMPLATE_DIR.glob("*.png"))
    assert committed_names == sorted([
        ui_config.BB_HOME_ATTACK_ICON,
        ui_config.BB_FIND_NOW_ICON,
        ui_config.BB_RESULT_RETURN_ICON,
    ])
    for name in committed_names:
        img = read_image(ui_config.BB_UI_TEMPLATE_DIR / name)
        h, w = img.shape[:2]
        assert 0 < w <= 150 and 0 < h <= 150
        assert np.any(np.std(img, axis=(0, 1)) > 0)


# ---------- BBScreenObservation validation ----------

def test_bb_screen_observation_validation():
    assert BBScreenObservation("unknown", 0.0) == BBScreenObservation("unknown", 0.0, None, None)
    assert BBScreenObservation("bb_home", 0.92, (200, 950)).stage is None
    assert BBScreenObservation("bb_attack_menu", 0.85, (1900, 900)).stage is None
    assert BBScreenObservation("bb_result", 0.88, (1200, 932)).stage is None
    assert BBScreenObservation("bb_scouting", 1.0, None, stage=1).stage == 1
    assert BBScreenObservation("bb_stage_2_scouting", 0.91, None, stage=2).stage == 2

    with pytest.raises(ValueError, match="Invalid BB screen state"):
        BBScreenObservation("home", 0.9, (100, 100))  # type: ignore[arg-type]

    for bad_conf in (-0.01, 1.01, math.nan, math.inf, True):
        with pytest.raises(ValueError, match="confidence"):
            BBScreenObservation("unknown", bad_conf)  # type: ignore[arg-type]

    for action_state in ("bb_home", "bb_attack_menu", "bb_result"):
        with pytest.raises(ValueError, match="requires action_pos"):
            BBScreenObservation(action_state, 0.9, None)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="stage=None"):
            BBScreenObservation(action_state, 0.9, (500, 500), stage=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="action_pos=None"):
        BBScreenObservation("unknown", 0.5, (10, 20))
    with pytest.raises(ValueError, match="stage=None"):
        BBScreenObservation("unknown", 0.5, None, stage=1)

    with pytest.raises(ValueError, match="action_pos=None"):
        BBScreenObservation("bb_scouting", 1.0, (100, 100), stage=1)
    for bad_stage in (None, 2, 0, True):
        with pytest.raises(ValueError, match="stage=1"):
            BBScreenObservation("bb_scouting", 1.0, None, stage=bad_stage)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="action_pos=None"):
        BBScreenObservation("bb_stage_2_scouting", 0.9, (100, 100), stage=2)
    for bad_stage in (None, 1, 3, True):
        with pytest.raises(ValueError, match="stage=2"):
            BBScreenObservation("bb_stage_2_scouting", 0.9, None, stage=bad_stage)  # type: ignore[arg-type]


# ---------- BBScreenStateDetector default (calibrated) & empty tmp_path ----------

def test_detector_default_calibrated_and_empty_dir_safe_gates(victory_001, tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="builder_base.screen_state"):
        default_det = BBScreenStateDetector()
        assert default_det.available is True
        assert default_det.nav_available is True
        assert default_det.result_available is True
        assert default_det.stage2_available is True
        assert [r for r in caplog.records if r.levelno == logging.WARNING] == []

        # HV victory screen must never false-positive as any BB UI state.
        obs_hv = default_det.classify(victory_001)
        assert obs_hv.state == "unknown"
        assert obs_hv.action_pos is None
        assert obs_hv.stage is None
        assert default_det.is_result_screen(victory_001) is False
        assert default_det.return_home_button_pos(victory_001) is None

        # Empty template directory disables all gates and logs 1 warning per missing required template.
        detector = BBScreenStateDetector(ui_template_dir=tmp_path)
        assert detector.available is False
        assert detector.nav_available is False
        assert detector.result_available is False
        assert detector.stage2_available is False

        init_warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(init_warnings) == 3
        for icon_name in (
            ui_config.BB_HOME_ATTACK_ICON,
            ui_config.BB_FIND_NOW_ICON,
            ui_config.BB_RESULT_RETURN_ICON,
        ):
            assert sum(icon_name in r.getMessage() for r in init_warnings) == 1

        # Repeated runtime calls must never emit additional warnings or crash.
        for _ in range(3):
            obs = detector.classify(victory_001)
            assert obs == BBScreenObservation("unknown", 0.0, None, None)
            assert detector.is_result_screen(victory_001) is False
            assert detector.return_home_button_pos(victory_001) is None
            assert detector.scores(victory_001) == {
                "bb_result": -1.0,
                "bb_home": -1.0,
                "bb_attack_menu": -1.0,
                "bb_stage_2_scouting": -1.0,
            }

        after_warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(after_warnings) == 3

    device = FakeDevice(frames=[victory_001])
    assert wait_for_result(device, default_det, timeout_s=0.0, poll_s=0.1) is False
    assert wait_for_result(device, detector, timeout_s=0.0, poll_s=0.1) is False


# ---------- Multi-scale real crop tests in tmp_path ----------

@pytest.mark.parametrize(
    "target_size,expected_pos",
    [
        ((1600, 720), (800, 609)),
        ((2400, 1080), (1200, 914)),
        ((1200, 540), (600, 457)),
    ],
)
def test_detector_multiscale_result_with_real_fixture_crop(
    victory_001, tmp_path, target_size, expected_pos
):
    # Real text-free top-center patch crop from tests/fixtures/results/result_victory_001.jpg.
    crop_ui_template(
        VICTORY_001_PATH,
        (347, 253, 93, 90),
        ui_config.BB_RESULT_RETURN_ICON,
        output_dir=tmp_path,
    )
    detector = BBScreenStateDetector(ui_template_dir=tmp_path)
    assert detector.result_available is True
    assert detector.stage2_available is True
    assert detector.nav_available is False
    assert detector.available is False

    w, h = target_size
    if (victory_001.shape[1], victory_001.shape[0]) == target_size:
        frame = victory_001
    else:
        interp = cv2.INTER_CUBIC if w > victory_001.shape[1] else cv2.INTER_AREA
        frame = cv2.resize(victory_001, target_size, interpolation=interp)

    assert detector.is_result_screen(frame) is True
    pos = detector.return_home_button_pos(frame)
    assert pos is not None
    assert 0 <= pos[0] < w and 0 <= pos[1] < h
    assert abs(pos[0] - expected_pos[0]) <= 3
    assert abs(pos[1] - expected_pos[1]) <= 3

    obs = detector.classify(frame, scouting_army_fn=lambda _: True)
    assert obs.state == "bb_result"
    assert obs.confidence >= ui_config.BB_RESULT_MATCH_THRESHOLD
    assert obs.action_pos == pos
    assert obs.stage is None

    device = FakeDevice(frames=[frame])
    assert wait_for_result(device, detector, timeout_s=0.0, poll_s=0.1) is True


def test_detector_nav_available_and_scouting_stage_transitions(base_001, victory_001, tmp_path):
    # Scouting classification without UI modal matches (Stage 1 default).
    empty_det = BBScreenStateDetector(ui_template_dir=tmp_path)
    s1 = empty_det.classify(base_001, scouting_army_fn=lambda _: True)
    assert s1 == BBScreenObservation("bb_scouting", 1.0, action_pos=None, stage=1)
    assert empty_det.classify(base_001, scouting_army_fn=lambda _: False).state == "unknown"

    # Stage 2 banner crop in tmp_path from real top-center patch of base_001.png.
    crop_ui_template(
        BASE_001_PATH,
        (1160, 20, 80, 60),
        ui_config.BB_STAGE2_BANNER_ICON,
        output_dir=tmp_path,
    )
    stage2_det = BBScreenStateDetector(ui_template_dir=tmp_path)
    assert stage2_det.stage2_available is True
    assert stage2_det.available is False

    for size in ((2400, 1080), (1600, 720), (1200, 540)):
        frame = base_001 if size == (2400, 1080) else cv2.resize(base_001, size, interpolation=cv2.INTER_AREA)
        s2 = stage2_det.classify(frame, scouting_army_fn=lambda _: True)
        assert s2.state == "bb_stage_2_scouting"
        assert s2.stage == 2
        assert s2.action_pos is None
        assert s2.confidence >= ui_config.BB_STAGE2_MATCH_THRESHOLD

    # Populate all 3 nav templates in tmp_path from real fixture patches -> nav_available True.
    crop_ui_template(
        BASE_001_PATH,
        (100, 840, 80, 60),
        ui_config.BB_HOME_ATTACK_ICON,
        output_dir=tmp_path,
    )
    crop_ui_template(
        BASE_001_PATH,
        (565, 148, 80, 60),
        ui_config.BB_FIND_NOW_ICON,
        output_dir=tmp_path,
    )
    crop_ui_template(
        VICTORY_001_PATH,
        (347, 253, 93, 90),
        ui_config.BB_RESULT_RETURN_ICON,
        output_dir=tmp_path,
    )
    full_det = BBScreenStateDetector(ui_template_dir=tmp_path)
    assert full_det.result_available is True
    assert full_det.nav_available is True
    assert full_det.available is True
    assert full_det.stage2_available is True


def test_top_center_and_search_regions_respect_aspect_ratio_and_insets(victory_001):
    p_ref = ScreenProfile((2400, 1080))
    assert top_center(p_ref, 1200, 100) == (1200, 100)

    # 16:9 screen: horizontal center is 960, scale is 1.0 -> no horizontal stretching.
    p_16_9 = ScreenProfile((1920, 1080))
    assert top_center(p_16_9, 1200, 100) == (960, 100)
    assert BBScreenStateDetector.search_region(p_16_9, "bb_home") == (80, 820, 420, 1075)
    assert BBScreenStateDetector.search_region(p_16_9, "bb_attack_menu") == (220, 80, 580, 320)
    assert BBScreenStateDetector.search_region(p_16_9, "bb_result") == (180, 280, 540, 620)
    assert BBScreenStateDetector.search_region(p_16_9, "bb_stage_2_scouting") == (
        510,
        0,
        1410,
        280,
    )

    with pytest.raises(ValueError, match="No search region"):
        BBScreenStateDetector.search_region(p_ref, "unknown")

    with pytest.raises(ValueError, match="ScreenProfile"):
        BBScreenStateDetector(profile=ScreenProfile((2400, 1080))).classify(victory_001)

    with pytest.raises(ValueError, match="BGR uint8"):
        BBScreenStateDetector().classify(np.zeros((100, 200), dtype=np.uint8))


# ---------- BBVision: analyze_base, detect_army, detect_stage ----------

def test_bb_vision_analyze_base_on_real_scouting_and_zoomed_fixtures(base_001, zoom_001):
    vision = BBVision()

    base = vision.analyze_base(base_001)
    assert base.screen_size == (2400, 1080)
    assert base.zoom_ok is True
    assert base.hidden_bottom is True
    assert base.core_center is not None
    assert len(base.spawn_points) > 0
    assert base.loot == Loot(0, 0, 0)
    assert base.town_hall is None
    assert base.defenses == []
    assert any("bangunan Builder Base" in msg for msg in vision.diagnostics)

    zoomed = vision.analyze_base(zoom_001)
    assert zoomed.zoom_ok is False
    assert zoomed.loot == Loot(0, 0, 0)


@pytest.mark.parametrize("size", [(2400, 1080), (1600, 720)])
def test_bb_vision_rejects_intact_home_village_frame_with_spells(base_001, size):
    vision = BBVision()
    frame = base_001 if size == (2400, 1080) else cv2.resize(base_001, size, interpolation=cv2.INTER_AREA)

    army = vision.detect_army(frame)
    assert army == []
    assert vision.detections == []
    assert "Layar tampak seperti Home Village (kartu spell/CC), bukan Builder Base" in vision.diagnostics


def test_bb_vision_rejects_clan_castle_cyan_card(bb_scouting_frame, monkeypatch):
    import builder_base.vision as bb_vision_mod

    orig_features = bb_vision_mod._card_features
    calls = 0

    def fake_features(image, card):
        nonlocal calls
        calls += 1
        feats = orig_features(image, card)
        # Simulasikan slot ke-4 (hero tanpa count) sebagai kartu Clan Castle cyan.
        if calls == 4:
            return {**feats, "cc_cyan": 0.48, "hdr_purple": 0.0, "hr_white": 0.0, "hr_dark": 0.0}
        return feats

    monkeypatch.setattr(bb_vision_mod, "_card_features", fake_features)
    vision = BBVision()
    assert vision.detect_army(bb_scouting_frame) == []
    assert vision.detections == []
    assert "Layar tampak seperti Home Village (kartu spell/CC), bukan Builder Base" in vision.diagnostics


@pytest.mark.parametrize("size", [(2400, 1080), (1600, 720)])
def test_bb_vision_detect_army_never_emits_spell_or_cc_and_integrates_strategy(
    bb_scouting_frame, size
):
    vision = BBVision()
    frame = (
        bb_scouting_frame
        if size == (2400, 1080)
        else cv2.resize(bb_scouting_frame, size, interpolation=cv2.INTER_AREA)
    )

    army = vision.detect_army(frame)
    assert len(army) == 5
    assert all(slot.kind in {"troop", "hero"} for slot in army)
    assert not any(slot.kind in {"spell", "clan_castle", "siege"} for slot in army)
    assert [(s.name, s.kind, s.count) for s in army] == [
        ("unknown_troop_1", "troop", 9),
        ("unknown_troop_2", "troop", 2),
        ("unknown_troop_3", "troop", 5),
        ("unknown_hero_1", "hero", 1),
        ("unknown_hero_2", "hero", 1),
    ]
    assert all(s.ready and s.ability_ready in (None, False) for s in army)

    # End-to-end check: BBVision output feeds directly into bb_rule_based_plan without error.
    base = vision.analyze_base(frame)
    plan = bb_rule_based_plan(base, army)
    assert plan.actions[-1].type == "end"
    assert any(a.type == "deploy" for a in plan.actions)
    first_troop_t = min(a.t_ms for a in plan.actions if a.type == "deploy" and a.unit == "unknown_troop_1")
    first_hero_t = min(a.t_ms for a in plan.actions if a.type == "deploy" and a.unit == "unknown_hero_1")
    assert first_troop_t < first_hero_t


def test_bb_vision_detect_army_returns_zero_slots_on_result_and_black_screens(
    victory_001, defeat_001
):
    vision = BBVision()
    assert vision.detect_army(victory_001) == []
    assert vision.detect_army(defeat_001) == []
    assert vision.detect_army(FakeDevice().screenshot()) == []


def test_bb_vision_ability_ready_helper_and_stage_detection(base_001, tmp_path):
    profile = ScreenProfile((base_001.shape[1], base_001.shape[0]))
    hero_card = BBox(857, 899, 126, 168)

    # Uncalibrated -> None; calibrated on real undeployed scouting card -> False.
    assert detect_ability_ready(base_001, profile, hero_card, calibrated=False) is None
    assert detect_ability_ready(base_001, profile, hero_card, calibrated=True) is False

    vision = BBVision()
    assert vision.detect_stage(base_001) == 1

    crop_ui_template(
        BASE_001_PATH,
        (1160, 20, 80, 60),
        ui_config.BB_STAGE2_BANNER_ICON,
        output_dir=tmp_path,
    )
    det = BBScreenStateDetector(ui_template_dir=tmp_path)
    assert vision.detect_stage(base_001, screen_detector=det) == 2

    with pytest.raises(ValueError, match="ScreenProfile"):
        BBVision(profile=ScreenProfile((1200, 540))).analyze_base(base_001)


def test_bb_vision_unreadable_count_stays_troop_not_hero(bb_scouting_frame, tmp_path):
    # Copy real digit templates into tmp_path excluding '9' so slot 0 (x9) is unreadable.
    src = vision_config.TEMPLATE_DIR
    catalog = json.loads((src / vision_config.LABELS_NAME).read_text(encoding="utf-8"))
    kept = []
    for record in catalog["templates"]:
        if record.get("approved") is not True:
            continue
        if record["category"] not in {"count_digit", "loot_digit"} or record["label"] == "9":
            continue
        rel = Path(record["path"])
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, dest)
        kept.append(record)
    (tmp_path / vision_config.LABELS_NAME).write_text(
        json.dumps({"version": 1, "approved": True, "templates": kept}),
        encoding="utf-8",
    )

    vision = BBVision(digit_template_dir=tmp_path)
    army = vision.detect_army(bb_scouting_frame)
    assert len(army) == 5
    assert army[0].name == "unknown_troop_1"
    assert army[0].kind == "troop"
    assert army[0].count == 0
    assert army[0].ready is False
    assert any("tidak terbaca" in msg for msg in vision.diagnostics)


def test_bb_vision_caps_unknown_hero_at_two(bb_scouting_frame, monkeypatch):
    import builder_base.vision as bb_vision_mod

    vision = BBVision()
    monkeypatch.setattr(vision, "_read_count", lambda *a, **k: None)
    monkeypatch.setattr(bb_vision_mod, "_has_count_glyph", lambda _f: False)
    monkeypatch.setattr(bb_vision_mod, "_is_clan_castle", lambda _f: False)

    army = vision.detect_army(bb_scouting_frame)
    assert len(army) == 5
    heroes = [s for s in army if s.kind == "hero"]
    troops = [s for s in army if s.kind == "troop"]
    assert [(h.name, h.count, h.ready) for h in heroes] == [
        ("unknown_hero_1", 1, True),
        ("unknown_hero_2", 1, True),
    ]
    assert [(t.name, t.count, t.ready) for t in troops] == [
        ("unknown_troop_1", 0, False),
        ("unknown_troop_2", 0, False),
        ("unknown_troop_3", 0, False),
    ]
    assert sum("tidak terbaca" in msg for msg in vision.diagnostics) == 3


def test_bb_vision_optional_approved_building_manifest_in_tmp_path(base_001, tmp_path):
    buildings_dir = tmp_path / "buildings"
    hall_res = crop_ui_template(
        BASE_001_PATH,
        (1147, 455, 109, 103),
        "bh_01.png",
        output_dir=buildings_dir,
    )
    def_res = crop_ui_template(
        BASE_001_PATH,
        (1025, 453, 67, 69),
        "crusher_01.png",
        output_dir=buildings_dir,
    )
    manifest = {
        "approved": True,
        "templates": [
            {
                "name": "bh_01",
                "label": "BuilderHall",
                "category": "town_hall",
                "path": "bh_01.png",
                "sha256": hall_res.sha256,
                "approved": True,
                "threshold": 0.85,
            },
            {
                "name": "crusher_01",
                "label": "Crusher",
                "category": "defense",
                "path": "crusher_01.png",
                "sha256": def_res.sha256,
                "approved": True,
                "threshold": 0.85,
            },
        ],
    }
    (buildings_dir / ui_config.BB_MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    vision = BBVision(bb_template_dir=tmp_path)
    base = vision.analyze_base(base_001)
    assert base.town_hall is not None and base.town_hall.label == "BuilderHall"
    assert any(d.label == "Crusher" for d in base.defenses)


# ---------- Calibrate helper & CLI ----------

def test_crop_ui_template_rescales_to_reference_and_computes_sha256(tmp_path, capsys):
    result = crop_ui_template(
        VICTORY_001_PATH,
        (947, 588, 82, 67),
        "bb_result_return_icon.png",
        (2400, 1080),
        output_dir=tmp_path,
    )
    captured = capsys.readouterr().out

    assert result.output_path == tmp_path / "bb_result_return_icon.png"
    assert result.output_path.is_file()
    assert result.source_size == (1600, 720)
    # 82 / (2/3) = 123, 67 / (2/3) = 100.5 -> round = 100
    assert result.template_size == (123, 100)
    saved_img = read_image(result.output_path)
    assert (saved_img.shape[1], saved_img.shape[0]) == (123, 100)

    expected_sha = hashlib.sha256(result.output_path.read_bytes()).hexdigest()
    assert result.sha256 == expected_sha
    assert result.self_match_score >= 0.95
    assert expected_sha in captured
    assert "123x100" in captured
    assert "self_match=" in captured

    # Duplicate write fails unless overwrite=True.
    with pytest.raises(FileExistsError):
        crop_ui_template(
            VICTORY_001_PATH,
            (947, 588, 82, 67),
            "bb_result_return_icon.png",
            output_dir=tmp_path,
        )
    overwritten = crop_ui_template(
        VICTORY_001_PATH,
        (947, 588, 82, 67),
        "bb_result_return_icon.png",
        output_dir=tmp_path,
        overwrite=True,
    )
    assert overwritten.sha256 == expected_sha

    with pytest.raises(ValueError, match="di luar ukuran"):
        crop_ui_template(
            VICTORY_001_PATH,
            (1550, 588, 100, 67),
            "bad.png",
            output_dir=tmp_path,
        )


def test_calibrate_cli_crop_and_verify(tmp_path, capsys):
    cli_dir = tmp_path / "cli_ui"
    rc_crop = calibrate_main(
        [
            "crop",
            str(VICTORY_001_PATH),
            "--rect",
            "947",
            "588",
            "82",
            "67",
            "--name",
            ui_config.BB_RESULT_RETURN_ICON,
            "--out-dir",
            str(cli_dir),
        ]
    )
    assert rc_crop == 0
    capsys.readouterr()

    rc_verify = calibrate_main(
        [
            "verify",
            str(VICTORY_001_PATH),
            "--ui-dir",
            str(cli_dir),
        ]
    )
    assert rc_verify == 0
    verify_json = json.loads(capsys.readouterr().out)
    assert verify_json["result_available"] is True
    assert verify_json["observation"]["state"] == "bb_result"
    assert verify_json["army_slots"] == []
