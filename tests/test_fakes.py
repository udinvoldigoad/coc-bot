import numpy as np
import pytest

from core.contracts import BattlePlan, Action, Side
from core.fakes import (
    REFERENCE_SIZE,
    FakeDevice,
    FakeExecutor,
    FakeStrategy,
    FakeVision,
    sample_army,
    sample_base,
    scale_point,
)


# ---------- sample data / scaling ----------

def test_scale_point_reference_is_identity():
    assert scale_point((1200, 540), REFERENCE_SIZE) == (1200, 540)


def test_scale_point_other_resolution():
    assert scale_point((1200, 540), (1200, 540)) == (600, 270)


@pytest.mark.parametrize("size", [REFERENCE_SIZE, (1600, 720), (3200, 1440)])
def test_sample_data_inside_screen(size):
    w, h = size
    base = sample_base(size)
    points = [sp.pos for sp in base.spawn_points] + [base.core_center]
    points += [s.slot_pos for s in sample_army(size)]
    for x, y in points:
        assert 0 <= x < w and 0 <= y < h
    assert base.screen_size == size
    assert {sp.side for sp in base.spawn_points} == set(Side)


def test_sample_army_covers_all_kinds():
    army = sample_army()
    assert {s.kind for s in army} == {"troop", "spell", "hero", "siege", "clan_castle"}
    assert any(not s.ready for s in army)


# ---------- FakeDevice ----------

def test_fake_device_default_blank_frame_matches_size():
    dev = FakeDevice(screen_size=(1600, 720))
    img = dev.screenshot()
    assert img.shape == (720, 1600, 3)
    assert dev.screen_size() == (1600, 720)


def test_fake_device_cycles_given_frames():
    a, b = np.zeros((2, 2, 3), np.uint8), np.ones((2, 2, 3), np.uint8)
    dev = FakeDevice(frames=[a, b])
    assert [dev.screenshot() is f for f in (a, b, a)] == [True, True, True]


def test_fake_device_records_taps_and_swipes():
    dev = FakeDevice()
    dev.tap(1, 2)
    dev.swipe(1, 2, 3, 4)
    dev.swipe(5, 6, 7, 8, duration_ms=100)
    assert dev.taps == [(1, 2)]
    assert dev.swipes == [(1, 2, 3, 4, 300), (5, 6, 7, 8, 100)]
    assert [c.name for c in dev.calls] == ["tap", "swipe", "swipe"]


# ---------- FakeVision ----------

def test_fake_vision_returns_given_data_and_records_input():
    base, army = sample_base(), sample_army()[:2]
    vision = FakeVision(base=base, army=army)
    img = object()
    assert vision.analyze_base(img) is base
    assert vision.detect_army(img) == army
    assert vision.analyzed == [img] and vision.army_requests == [img]


def test_fake_vision_defaults_to_samples():
    vision = FakeVision()
    assert vision.analyze_base(None).town_hall is not None
    assert len(vision.detect_army(None)) == len(sample_army())


# ---------- FakeStrategy ----------

def test_fake_strategy_returns_given_plan():
    plan = BattlePlan([Action(0, "end")])
    strat = FakeStrategy(plan)
    assert strat.plan_attack(sample_base(), sample_army()) is plan
    assert len(strat.requests) == 1


def test_fake_strategy_default_plan_is_valid():
    base, army = sample_base(), sample_army()
    plan = FakeStrategy().plan_attack(base, army)
    acts = plan.actions
    assert acts[-1].type == "end"

    weak = {sp.pos for sp in base.spawn_points_on(base.weak_side)}
    deploys = [a for a in acts if a.type == "deploy"]
    assert deploys and all(a.pos in weak for a in deploys)

    spells = [a for a in acts if a.type == "spell"]
    assert spells and all(a.pos == base.core_center for a in spells)

    used = {a.unit for a in acts if a.unit}
    not_ready = {s.name for s in army if not s.ready}
    assert used.isdisjoint(not_ready)


def test_fake_strategy_no_spawn_points_only_ends():
    base = sample_base()
    base.spawn_points = []
    base.core_center = None
    base.town_hall = None
    plan = FakeStrategy().plan_attack(base, sample_army())
    assert [a.type for a in plan.actions] == ["end"]


# ---------- FakeExecutor ----------

def test_fake_executor_dry_run_does_not_tap():
    dev, ex = FakeDevice(), FakeExecutor()
    plan = FakeStrategy().plan_attack(sample_base(), sample_army())
    ex.execute(plan, sample_army(), dev)
    assert dev.taps == []
    assert ex.executed == [(plan, True)]


def test_fake_executor_live_taps_slot_then_target():
    army = sample_army()
    slot = {s.name: s for s in army}
    plan = BattlePlan([
        Action(0, "deploy", "valkyrie", (500, 500), count=2),
        Action(500, "hero_ability", "barbarian_king"),
        Action(1000, "wait"),
        Action(1500, "end"),
    ])
    dev = FakeDevice()
    FakeExecutor().execute(plan, army, dev, dry_run=False)
    assert dev.taps == [
        slot["valkyrie"].slot_pos, (500, 500), (500, 500),
        slot["barbarian_king"].slot_pos,
    ]


# ---------- end-to-end pipeline dengan fakes ----------

def test_pipeline_with_fakes():
    dev, vision, strat, ex = FakeDevice(), FakeVision(), FakeStrategy(), FakeExecutor()
    img = dev.screenshot()
    base, army = vision.analyze_base(img), vision.detect_army(img)
    plan = strat.plan_attack(base, army)
    ex.execute(plan, army, dev, dry_run=False)
    assert dev.taps


def test_sample_army_slots_anchored_bottom_left_on_wide_screen():
    # 16:9 tinggi sama: slot kiri tidak bergeser walau layar lebih sempit
    assert [s.slot_pos for s in sample_army((1920, 1080))] == [s.slot_pos for s in sample_army()]


# ---------- zoom_out / pan / zoom_ok / hidden_bottom ----------

def test_sample_base_zoom_flags_default_is_normal_20_9():
    base = sample_base()
    assert base.zoom_ok is True and base.hidden_bottom is True
    base = sample_base(zoom_ok=False, hidden_bottom=False)
    assert base.zoom_ok is False and base.hidden_bottom is False


def test_fake_device_records_pan():
    dev = FakeDevice()
    dev.pan(0, -200)
    dev.pan(150, 0)
    assert dev.pans == [(0, -200), (150, 0)]
    assert dev.taps == [] and dev.swipes == []


def test_fake_device_records_zoom_out():
    dev = FakeDevice()
    assert dev.zoom_outs == 0
    dev.zoom_out()
    dev.zoom_out()
    assert dev.zoom_outs == 2
    assert [c.name for c in dev.calls] == ["zoom_out", "zoom_out"]


def test_fake_vision_sequence_then_repeats_last():
    cut, full = sample_base(zoom_ok=False), sample_base()
    vision = FakeVision(base=[cut, full])
    assert vision.analyze_base(1) is cut
    assert vision.analyze_base(2) is full
    assert vision.analyze_base(3) is full
    assert vision.base is full
    assert vision.analyzed == [1, 2, 3]


def test_fake_vision_rejects_empty_sequence():
    with pytest.raises(ValueError):
        FakeVision(base=[])


def test_pipeline_zooms_out_until_zoom_ok_ignoring_hidden_bottom():
    # hidden_bottom=True normal di 20:9: tidak boleh memicu zoom_out tambahan
    dev = FakeDevice()
    vision = FakeVision(base=[sample_base(zoom_ok=False), sample_base(hidden_bottom=True)])

    dev.zoom_out()
    base = vision.analyze_base(dev.screenshot())
    for _ in range(3):
        if base.zoom_ok:
            break
        dev.zoom_out()
        base = vision.analyze_base(dev.screenshot())

    assert base.zoom_ok and base.hidden_bottom
    assert dev.zoom_outs == 2
    assert [c.name for c in dev.calls] == ["zoom_out", "screenshot", "zoom_out", "screenshot"]
