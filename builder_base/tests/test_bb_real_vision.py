"""BB 2.0 regressions; private real captures are optional and never committed.

CI uses committed real HV captures plus geometry/contract tests. No generated
image stands in for a real Builder Base screenshot.
"""
from pathlib import Path
import os

import cv2
import numpy as np
import pytest

from builder_base import config, ui_config
from builder_base.boundary import analyze_bb_boundary, is_bb_cave, outer_grass_spawns
from builder_base.executor import BBExecutor
from builder_base.strategy import BBStrategy
from builder_base.vision import BBVision, detect_ability_ready
from core.contracts import BBox, ScreenProfile, Side
from core.fakes import FakeDevice
from vision import config as hv_config
from vision.tools.auto_army import bottom_center
from vision.tools.crop_templates import read_image

BB_CAPTURES_DIR = Path(os.environ.get(
    "BB_CAPTURES_DIR",
    "D:/Orca-Project/Clash-of-Clans-AutoPilot/integration/debug_out/user_uploads/bb_captures",
))
real_capture = pytest.mark.skipif(not BB_CAPTURES_DIR.is_dir(), reason="Private BB captures absent")


@pytest.mark.parametrize("size", [(2400,1080),(1600,720),(1200,540)])
def test_hv_divider_does_not_enter_real_bb_path(size):
    image = cv2.resize(read_image(hv_config.FIXTURE_DIR / "bases/base_001.png"),size)
    vision = BBVision()
    assert not vision._is_bb_bar(image,ScreenProfile(size))
    assert not is_bb_cave(image)
    assert vision.detect_army(image) == []
    assert any("Home Village" in d for d in vision.diagnostics)
    assert vision.analyze_base(image).zoom_ok


def test_spell_free_legacy_capture_still_has_five_slots():
    image = read_image(hv_config.FIXTURE_DIR / "bases/base_001.png")
    image[896:1075,1135:1565] = image[896:1075,1565:1995]
    slots = BBVision().detect_army(image)
    assert [s.kind for s in slots] == ["troop"]*3 + ["hero"]*2
    assert all(s.ready for s in slots)


@pytest.mark.parametrize("size,insets", [((2400,1080),(0,0,0,0)),
    ((1600,720),(0,0,0,0)),((1200,540),(0,0,0,0)),((1920,1080),(0,0,0,0)),
    ((1680,800),(40,40,40,40))])
def test_corridor_geometry_avoids_cliffs_and_hud(size,insets):
    profile = ScreenProfile(size,insets=insets)
    points = outer_grass_spawns(profile)
    assert {p.side for p in points} == set(Side)
    assert len({p.pos for p in points}) == len(points)
    cx,cy = bottom_center(profile,*config.BB_CAVE_CENTER)
    for p in points:
        x = (p.pos[0]-cx)/profile.scale + config.BB_CAVE_CENTER[0]
        y = (p.pos[1]-cy)/profile.scale + config.BB_CAVE_CENTER[1]
        cliff = abs(x-1210)/905 + abs(y-420)/652
        assert .965 < cliff < 1.0
        assert 104 <= y <= 856
        assert not (x < 979 and y > 671)
        assert not (x > 1951 and y > 721)


def test_corridor_excludes_red_envelope():
    profile = ScreenProfile((2400,1080))
    # Geometric envelope, not a fake screenshot: an enlarged buildable diamond.
    hull = np.array([[340,420],[1210,-205],[2080,420],[1210,1045]],np.int32)
    points = outer_grass_spawns(profile,hull)
    assert points
    assert all(cv2.pointPolygonTest(hull,p.pos,True) < -2 for p in points)


def test_boundary_fails_closed_without_cave_flanks():
    image = read_image(hv_config.FIXTURE_DIR / "bases/base_001.png")
    assert analyze_bb_boundary(image,ScreenProfile((2400,1080))) == (False,True,[],None)


def test_navigation_calibration_does_not_enable_ability(monkeypatch):
    image = read_image(hv_config.FIXTURE_DIR / "bases/base_001.png")
    monkeypatch.setattr(ui_config,"BB_UI_CALIBRATED",True)
    monkeypatch.delattr(ui_config,"BB_ABILITY_CALIBRATED",raising=False)
    assert detect_ability_ready(image,ScreenProfile((2400,1080)),BBox(1137,896,130,170)) is None


@pytest.mark.parametrize("count", [None,0,2,4])
def test_bb_count_reader_only_uses_right_header(monkeypatch,count):
    image = read_image(hv_config.FIXTURE_DIR / "bases/base_001.png")
    profile = ScreenProfile((2400,1080))
    vision = BBVision()
    # Exercise classification using an actual screenshot crop, isolated from discovery.
    card = BBox(545,882,132,184)
    monkeypatch.setattr(vision,"_bb_cards",lambda *_: [card])
    seen = []
    def read_count(_image,_profile,region):
        seen.append(region)
        return count
    monkeypatch.setattr(vision,"_read_count",read_count)
    slot, = vision._detect_bb_army(image,profile)
    assert slot.kind == "troop"
    assert slot.count == (1 if count is None else count)
    assert seen[0].x >= card.x+card.w*.39
    if count == 0:
        assert not slot.ready


STAGE1 = [("hero",1,True),("troop",1,True),("troop",1,True),("troop",4,True),("troop",1,True)]
STAGE1_ARCHER = [("hero",1,True),("troop",1,True),("troop",4,True),("troop",4,True),("troop",1,True)]
STAGE2 = [("hero",1,True),("troop",1,False),("troop",1,True),("troop",2,True),("troop",1,False)]
NAMES_TWO_GIANT = ["battle_machine", "boxer_giant", "boxer_giant_2", "baby_dragon", "cannon_cart"]
NAMES_TWO_BABY = ["battle_machine", "boxer_giant", "baby_dragon", "baby_dragon_2", "cannon_cart"]
NAMES_ARCHER = ["battle_machine", "boxer_giant", "sneaky_archer", "baby_dragon", "cannon_cart"]


@real_capture
@pytest.mark.parametrize("filename,expected,expected_names", [
    ("bb_stage1_scouting_002.jpg", STAGE1, NAMES_TWO_GIANT),
    ("bb_stage2_scouting_001.jpg", STAGE2, NAMES_TWO_BABY),
    ("bb_stage1_scouting_001.png", STAGE1[:3]+[("troop",0,False)]+STAGE1[4:], NAMES_TWO_GIANT),
    ("bb_stage1_forest_001.png", STAGE1, NAMES_TWO_BABY),
    ("bb_stage1_forest_004.png", STAGE1_ARCHER, NAMES_ARCHER),
])
@pytest.mark.parametrize("size", [None,(2400,1080),(1600,720),(1200,540)])
def test_private_real_army_and_cave(filename,expected,expected_names,size,tmp_path):
    path = BB_CAPTURES_DIR / filename
    if not path.is_file():
        pytest.skip(f"Optional capture missing: {filename}")
    image = read_image(path)
    if size:
        image = cv2.resize(image,size)
    vision = BBVision()
    army = vision.detect_army(image)
    assert [(s.kind,s.count,s.ready) for s in army] == expected
    assert [s.name for s in army] == expected_names
    assert all(s.ability_ready is None for s in army)
    base = vision.analyze_base(image)
    assert base.zoom_ok and base.hidden_bottom and base.core_center
    assert {p.side for p in base.spawn_points} == set(Side)
    plan = BBStrategy(use_llm=False).plan_stage(base,army,stage=2 if expected == STAGE2 else 1)
    device = FakeDevice(frames=[image])
    assert BBExecutor(debug_out=tmp_path).execute(plan,army,device,dry_run=True,frame=image) == 0
    assert device.taps == []
    deployed = {a.unit for a in plan.actions if a.type == "deploy"}
    assert deployed and deployed <= {s.name for s in army if s.ready}


@real_capture
@pytest.mark.parametrize("filename", ["bb_stage1_scouting_002.jpg","bb_stage2_scouting_001.jpg","bb_stage1_forest_001.png","bb_stage1_forest_004.png"])
@pytest.mark.parametrize("size", [(2400,1080),(1600,720),(1200,540)])
def test_private_zoomed_cave_rejected(filename,size):
    path = BB_CAPTURES_DIR / filename
    if not path.is_file():
        pytest.skip(f"Optional capture missing: {filename}")
    image = cv2.resize(read_image(path),size)
    w,h = size
    # Preserve the BB army bar on the bottom 20% while zooming the battlefield 1.4x (as on live phone).
    bar_y = int(h * 0.80)
    top = image[:bar_y]
    th, tw = top.shape[:2]
    cw, ch = round(tw / 1.4), round(th / 1.4)
    zoomed = image.copy()
    zoomed[:bar_y] = cv2.resize(top[(th - ch) // 2 : (th + ch) // 2, (tw - cw) // 2 : (tw + cw) // 2], (tw, th))
    base = BBVision().analyze_base(zoomed)
    assert not base.zoom_ok
    assert base.spawn_points == []


def test_lookup_bb_unit_handles_duplicate_camp_suffix():
    from builder_base.catalog import has_active_ability, lookup_bb_unit

    assert lookup_bb_unit("baby_dragon_2").name == "baby_dragon"
    assert lookup_bb_unit("boxer_giant_2").name == "boxer_giant"
    assert has_active_ability("baby_dragon_2") is True
    assert lookup_bb_unit("unknown_troop_1") is None


def test_max_zoom_corridor_geometry_stays_inside_forest_diamond():
    profile = ScreenProfile((2400, 1080))
    points = outer_grass_spawns(
        profile,
        center_ref=config.BB_MAX_ZOOM_CENTER,
        cliff_radii=config.BB_MAX_ZOOM_CLIFF_RADII,
        outer_radii=config.BB_MAX_ZOOM_OUTER_RADII,
    )
    assert {p.side for p in points} == set(Side)
    cx, cy = config.BB_MAX_ZOOM_CENTER
    rx, ry = config.BB_MAX_ZOOM_CLIFF_RADII
    for p in points:
        d = abs(p.pos[0] - cx) / rx + abs(p.pos[1] - cy) / ry
        assert 0.95 < d < 1.0


@real_capture
@pytest.mark.parametrize("filename", ["bb_home_001.png","bb_attack_menu_001.png",
    "bb_result_stage1_001.jpg","bb_result_stage2_001.jpg"])
@pytest.mark.parametrize("size", [None,(2400,1080),(1600,720),(1200,540)])
def test_private_nonbattle_rejected(filename,size):
    image = read_image(BB_CAPTURES_DIR/filename)
    if size:
        image = cv2.resize(image,size)
    assert BBVision().detect_army(image) == []
