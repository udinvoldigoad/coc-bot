"""T56: Cannon Cart Mortar<->Wheels micro, ability tanpa interleave, push sinergis,
guard kartu mati BBExecutor, dan swapper troop pra-serangan."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import logging
import math
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from builder_base import config
from builder_base import pipeline as bbp
from builder_base import swapper as sw
from builder_base.contracts import BBBattleContext
from builder_base.executor import BBExecutor, _is_slot_card_alive
from builder_base.strategy import (BB_BABY_DRAGON_CAMP_GAP_REF, BB_CC_MORTAR_HOLD_MS, BB_CC_TOGGLES,
                                   BB_CC_WHEELS_ROLL_MS, BB_MICRO_AFTER_LAST_DEPLOY_MS, BBStrategy, bb_push_sides,
                                   bb_rule_based_plan, bb_split_camp_points, bb_spread_targets, build_bb_payload,
                                   cannon_cart_toggle_times, parse_bb_plan, pick_pro_side)
from builder_base.swapper import (BaseThreatProfile, SwapPlan, TroopSwapAction, analyze_base_threats,
                                  execute_bb_swaps, plan_bb_swaps, swap_button_pos)
from builder_base.tests.test_bb_catalog_strategy import MockLLM, bb_army, bb_base, check_plan_invariants, det, pj
from core.contracts import Action, ArmySlot, BattlePlan, ScreenProfile, Side
from core.fakes import FakeDevice
from strategy.geometry import SIDE_ABBR, side_spawns_sorted, usable_spawn_points
from strategy.playbook import select_pro_playbook

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "bases"

PRO_ARMY = [
    ("boxer_giant", "troop", 1),
    ("sneaky_archer", "troop", 4),
    ("baby_dragon", "troop", 4),
    ("cannon_cart", "troop", 1),
    ("battle_machine", "hero", 1),
]
GROUND_UNITS = ("boxer_giant", "battle_machine", "cannon_cart", "sneaky_archer")
ABBR_SIDE = {v: k for k, v in SIDE_ABBR.items()}
_ADJ = {
    Side.TOP_LEFT: {Side.TOP_RIGHT, Side.BOTTOM_LEFT},
    Side.TOP_RIGHT: {Side.TOP_LEFT, Side.BOTTOM_RIGHT},
    Side.BOTTOM_LEFT: {Side.TOP_LEFT, Side.BOTTOM_RIGHT},
    Side.BOTTOM_RIGHT: {Side.TOP_RIGHT, Side.BOTTOM_LEFT},
}


# ---------- Helper ----------

def deploys(plan: BattlePlan) -> list[Action]:
    return [a for a in plan.actions if a.type == "deploy"]


def abilities(plan: BattlePlan, unit: str | None = None) -> list[Action]:
    return [a for a in plan.actions if a.type == "hero_ability" and (unit is None or a.unit == unit)]


def deploy_end(plan: BattlePlan, unit: str) -> int:
    return max(a.t_ms for a in deploys(plan) if a.unit == unit)


def side_of(a: Action) -> str:
    return a.note.split("sisi ")[1].split()[0]


def bursts(plan: BattlePlan) -> list[tuple[str, int, int]]:
    """(unit, start, end) burst deploy: tap berurutan unit sama berjarak BB_SPREAD_STEP_MS."""
    out: list[list] = []
    for a in deploys(plan):
        if out and out[-1][0] == a.unit and a.t_ms - out[-1][2] == config.BB_SPREAD_STEP_MS:
            out[-1][2] = a.t_ms
        else:
            out.append([a.unit, a.t_ms, a.t_ms])
    return [tuple(b) for b in out]


def assert_no_ability_in_bursts(plan: BattlePlan) -> None:
    for a in abilities(plan):
        for unit, start, end in bursts(plan):
            assert not (start <= a.t_ms < end), (a, unit, start, end)
    # urutan eksekusi: tidak ada deploy di antara dua tap satu burst yang diselingi ability
    types = [(a.t_ms, a.type) for a in plan.actions]
    assert types == sorted(types, key=lambda x: x[0])


def assert_even_cannon_cycle(plan: BattlePlan, n: int = BB_CC_TOGGLES) -> list[int]:
    cc = abilities(plan, "cannon_cart")
    times = [a.t_ms for a in cc]
    assert len(times) == n and n % 2 == 0
    gaps = [b - a for a, b in zip(times, times[1:])]
    expected_gaps = [BB_CC_MORTAR_HOLD_MS if i % 2 == 0 else BB_CC_WHEELS_ROLL_MS for i in range(n - 1)]
    assert gaps == expected_gaps
    assert cc[-1].note.startswith("Cannon Cart Wheels") and cc[0].note.startswith("Cannon Cart Mortar")
    assert times[-1] <= config.BB_MAX_T_MS
    return times


def synergy_base():
    """Crusher dekat TL, Air Bombs dekat TR, Builder Hall condong ke bawah-kanan."""
    base = bb_base([det("Crusher", 820, 380), det("AirBombs", 1560, 300)])
    base.town_hall = det("BuilderHall", 1260, 580)
    base.core_center = None
    return base


# ---------- 1. Cannon Cart Mortar <-> Wheels ----------

def test_rule_based_cannon_cart_even_toggle_cycle_ends_in_wheels():
    base, army = bb_base(), bb_army(PRO_ARMY)
    plan = bb_rule_based_plan(base, army)
    check_plan_invariants(plan, base, army)
    times = assert_even_cannon_cycle(plan, BB_CC_TOGGLES)
    last = max(a.t_ms for a in deploys(plan))
    assert times[0] >= deploy_end(plan, "cannon_cart") + 4500 and times[0] >= last + 1200
    assert plan.actions[-1].type == "end" and plan.actions[-1].t_ms >= max(a.t_ms for a in plan.actions[:-1])


def test_llm_single_cannon_cart_toggle_gets_return_to_wheels():
    """bb_pro_live: LLM men-tap Cannon Cart 1x (macet di Mortar 87 dtk) -> bot melengkapi siklus."""
    base, army = bb_base(), bb_army(PRO_ARMY)
    llm = MockLLM(pj([
        {"t_ms": 0, "type": "deploy", "unit": "boxer_giant", "side": "TL", "count": 1},
        {"t_ms": 400, "type": "deploy", "unit": "battle_machine", "side": "TL"},
        {"t_ms": 800, "type": "deploy", "unit": "cannon_cart", "side": "TL", "count": 1},
        {"t_ms": 2200, "type": "deploy", "unit": "baby_dragon", "side": "TR", "count": 4},
        {"t_ms": 2600, "type": "hero_ability", "unit": "boxer_giant"},
        {"t_ms": 2860, "type": "deploy", "unit": "sneaky_archer", "side": "TL", "count": 4},
        {"t_ms": 3000, "type": "hero_ability", "unit": "cannon_cart"},
    ]))
    plan = BBStrategy(llm=llm).plan_attack(base, army)
    check_plan_invariants(plan, base, army)
    times = assert_even_cannon_cycle(plan, BB_CC_TOGGLES)
    assert times[0] >= 3000
    assert_no_ability_in_bursts(plan)
    last = max(a.t_ms for a in deploys(plan))
    for a in abilities(plan):
        if a.unit != "battle_machine":
            assert a.t_ms >= last + BB_MICRO_AFTER_LAST_DEPLOY_MS, a
    assert plan.actions[-1].t_ms >= times[-1]


def test_llm_many_cannon_cart_toggles_normalized_even():
    base, army = bb_base(), bb_army([("boxer_giant", "troop", 1), ("cannon_cart", "troop", 1)])
    acts = [{"t_ms": 0, "type": "deploy", "unit": "boxer_giant", "side": "TL", "count": 1},
            {"t_ms": 300, "type": "deploy", "unit": "cannon_cart", "side": "TL", "count": 1}]
    acts += [{"t_ms": 5000 + k * 1000, "type": "hero_ability", "unit": "cannon_cart"} for k in range(3)]
    parsed = parse_bb_plan(pj(acts), base, army, usable_spawn_points(base, army))
    assert_even_cannon_cycle(BattlePlan(parsed.actions), BB_CC_TOGGLES)


def test_fast_deploy_cannon_cart_two_toggles():
    base, army = bb_base(), bb_army(PRO_ARMY)
    plan = bb_rule_based_plan(base, army, BBBattleContext(fast_deploy=True))
    assert_even_cannon_cycle(plan, 2)


@pytest.mark.parametrize("first", [0, 120_000, 155_000, 175_000, 179_000])
def test_toggle_times_always_even_and_within_max(first):
    times = cannon_cart_toggle_times(first, 1000, 2000, False)
    assert len(times) % 2 == 0
    assert all(t <= config.BB_MAX_T_MS for t in times)
    assert times == sorted(times)


# ---------- 1b. Ability tanpa interleave & jeda realistis ----------

@pytest.mark.parametrize("fast", [False, True])
def test_rule_based_no_ability_inside_deploy_bursts(fast):
    base, army = synergy_base(), bb_army(PRO_ARMY)
    plan = bb_rule_based_plan(base, army, BBBattleContext(fast_deploy=fast))
    assert_no_ability_in_bursts(plan)
    last = max(a.t_ms for a in deploys(plan))
    for a in abilities(plan):
        if a.unit != "battle_machine":
            assert a.t_ms >= last + BB_MICRO_AFTER_LAST_DEPLOY_MS


def test_boxer_and_baby_dragon_wait_realistically():
    base, army = bb_base(), bb_army(PRO_ARMY)
    plan = bb_rule_based_plan(base, army)
    (box,) = abilities(plan, "boxer_giant")
    (baby,) = abilities(plan, "baby_dragon")
    assert box.t_ms >= deploy_end(plan, "boxer_giant") + 4000
    assert baby.t_ms >= deploy_end(plan, "baby_dragon") + 4200
    # LLM yang memicu ability terlalu cepat juga digeser
    llm = MockLLM(pj([
        {"t_ms": 0, "type": "deploy", "unit": "boxer_giant", "side": "TL", "count": 1},
        {"t_ms": 300, "type": "hero_ability", "unit": "boxer_giant"},
        {"t_ms": 500, "type": "deploy", "unit": "baby_dragon", "side": "TR", "count": 4},
        {"t_ms": 900, "type": "hero_ability", "unit": "baby_dragon"},
    ]))
    plan2 = BBStrategy(llm=llm).plan_attack(base, bb_army([("boxer_giant", "troop", 1), ("baby_dragon", "troop", 4)]))
    assert abilities(plan2, "boxer_giant")[0].t_ms >= deploy_end(plan2, "boxer_giant") + 4000
    assert abilities(plan2, "baby_dragon")[0].t_ms >= deploy_end(plan2, "baby_dragon") + 4200


def test_hero_ability_never_inside_later_burst():
    # Hero dideploy awal, sneaky wave 2 jatuh di sekitar hero +4000 ms: ability hero digeser.
    base = bb_base()
    army = bb_army([("battle_machine", "hero", 1), ("sneaky_archer", "troop", 4), ("raged_barbarian", "troop", 4)])
    acts = [{"t_ms": 0, "type": "deploy", "unit": "battle_machine", "side": "TL"},
            {"t_ms": 3700, "type": "deploy", "unit": "raged_barbarian", "side": "TL", "count": 4},
            {"t_ms": 3750, "type": "hero_ability", "unit": "battle_machine"}]
    parsed = parse_bb_plan(pj(acts), base, army, usable_spawn_points(base, army))
    assert_no_ability_in_bursts(BattlePlan(parsed.actions))


# ---------- 2. Push sinergis ----------

def test_synergistic_push_ground_together_air_flank_away_from_air_bombs():
    base, army = synergy_base(), bb_army(PRO_ARMY)
    spawns = usable_spawn_points(base, army)
    plan = bb_rule_based_plan(base, army)
    check_plan_invariants(plan, base, army)
    ground_sides = {side_of(a) for a in deploys(plan) if a.unit in GROUND_UNITS}
    air_sides = {side_of(a) for a in deploys(plan) if a.unit == "baby_dragon"}
    assert len(ground_sides) == 1 and len(air_sides) == 1
    (g,), (f,) = ground_sides, air_sides
    assert ABBR_SIDE[g] == pick_pro_side(base, spawns, air=False)
    assert g != "TL"                      # Crusher
    assert f != "TR" and f != g           # Air Bombs; flank terpisah
    assert ABBR_SIDE[f] in _ADJ[ABBR_SIDE[g]]
    assert f"flank DPS udara {f}" in plan.reasoning
    # Sneaky Archer di tepi LUAR sisi push (funnel)
    ordered = side_spawns_sorted(spawns, ABBR_SIDE[g])
    edges = {sp.pos for sp in ordered[:2] + ordered[-2:]}
    assert {a.pos for a in deploys(plan) if a.unit == "sneaky_archer"} <= edges
    # payload LLM memberi saran yang sama
    payload = build_bb_payload(base, army, spawns)
    assert payload["pro"] == {"entry": g, "flank": f}
    assert bb_push_sides(base, army, spawns) == (ABBR_SIDE[g], ABBR_SIDE[f])


def test_ground_only_army_single_side_and_air_only_army_avoids_air_bombs():
    base = synergy_base()
    ground = bb_army([("boxer_giant", "troop", 1), ("cannon_cart", "troop", 1), ("battle_machine", "hero", 1)])
    plan = bb_rule_based_plan(base, ground)
    assert len({side_of(a) for a in deploys(plan)}) == 1 and "flank" not in plan.reasoning
    air = bb_army([("baby_dragon", "troop", 4), ("beta_minion", "troop", 6)])
    plan = bb_rule_based_plan(base, air)
    assert "TR" not in {side_of(a) for a in deploys(plan)}


def test_prompt_and_playbook_teach_toggle_and_synergy():
    base, army = synergy_base(), bb_army(PRO_ARMY)
    llm = MockLLM(pj([{"t_ms": 0, "type": "deploy", "unit": "boxer_giant", "side": "BR", "count": 1}]))
    BBStrategy(llm=llm).plan_attack(base, army)
    system = llm.calls[0][0][0]["content"]
    for kw in ("TOGGLE Mortar<->Wheels", "Wheels", "setelah SEMUA deploy", "push BARENG", "Crusher", "Air Bombs"):
        assert kw in system, kw
    txt = select_pro_playbook("builder", base, army, stage=1)
    assert len(txt) <= 320
    for kw in ("TOGGLE", "Wheels", "Crusher", "AirBombs", "SEMUA deploy"):
        assert kw in txt, kw


# ---------- 3. Guard kartu mati BBExecutor ----------

@pytest.fixture(scope="module")
def bb_frame():
    """Fixture asli `base_001.png` (kartu berwarna) tanpa kartu spell HV."""
    img = cv2.imread(str(FIXTURE / "base_001.png"))
    assert img is not None
    out = img.copy()
    out[896:1075, 1135:1565] = img[896:1075, 1565:1995]
    return out


def _gray(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.now += max(0.0, s)


def _ability_plan(slot: ArmySlot) -> BattlePlan:
    return BattlePlan([
        Action(0, "deploy", slot.name, (900, 300), 1, note="deploy"),
        Action(5000, "hero_ability", slot.name, note="Cannon Cart Mortar 1/2"),
        Action(14000, "hero_ability", slot.name, note="Cannon Cart Wheels 2/2"),
        Action(14000, "end"),
    ])


def test_is_slot_card_alive_color_vs_grayscale(bb_frame):
    pos = (490, 983)  # kartu camp pertama di fixture asli
    assert _is_slot_card_alive(bb_frame, pos)
    assert not _is_slot_card_alive(_gray(bb_frame), pos)
    assert _is_slot_card_alive(None, pos)  # tanpa frame: ragu -> tetap tap


def test_executor_skips_ability_on_dead_card_keeps_on_alive(bb_frame, tmp_path, caplog):
    slot = ArmySlot("cannon_cart", "troop", 1, (490, 983))
    for latest, expected_ability_taps in ((bb_frame, 2), (_gray(bb_frame), 0)):
        device = FakeDevice(frames=[bb_frame])
        clock = _Clock()
        with caplog.at_level(logging.INFO, logger="builder_base.executor"):
            BBExecutor(tmp_path).execute(_ability_plan(slot), [slot], device, dry_run=False, frame=bb_frame,
                                         should_stop_fn=lambda: False, clock=clock, sleep=clock.sleep,
                                         latest_frame_fn=lambda f=latest: f)
        slot_taps = [t for t in device.taps if t == slot.slot_pos]
        assert len(slot_taps) == 1 + expected_ability_taps
        assert all(c.name != "screenshot" for c in device.calls)
    assert "skip ability cannon_cart (kartu mati/grayscale)" in caplog.text


def test_executor_uses_should_stop_last_frame(bb_frame, tmp_path):
    slot = ArmySlot("battle_machine", "hero", 1, (490, 983))
    gray = _gray(bb_frame)

    def should_stop():
        should_stop.last_frame = gray
        return False

    should_stop.last_frame = None
    device = FakeDevice(frames=[bb_frame])
    clock = _Clock()
    BBExecutor(tmp_path).execute(_ability_plan(slot), [slot], device, dry_run=False, frame=bb_frame,
                                 should_stop_fn=should_stop, clock=clock, sleep=clock.sleep)
    assert device.taps.count(slot.slot_pos) == 1  # hanya deploy, 2 ability dilewati


def test_executor_dry_run_no_extra_screenshots(bb_frame, tmp_path):
    slot = ArmySlot("cannon_cart", "troop", 1, (490, 983))
    device = FakeDevice(frames=[bb_frame])
    assert BBExecutor(tmp_path).execute(_ability_plan(slot), [slot], device, frame=bb_frame,
                                        latest_frame_fn=lambda: _gray(bb_frame)) == 0
    assert device.taps == [] and all(c.name != "screenshot" for c in device.calls)


# ---------- 4. Swapper ----------

def _slots(entries) -> list[ArmySlot]:
    return [ArmySlot(n, k, c, (400 + 150 * i, 983)) for i, (n, k, c) in enumerate(entries)]


def test_air_heavy_base_swaps_into_baby_dragon_keeps_one_tank():
    base = bb_base([det("Crusher", 800, 400), det("DoubleCannon", 1500, 300), det("MultiMortar", 1500, 700)])
    prof = analyze_base_threats(base)
    assert prof.recommended_style == "air_heavy" and prof.crusher_count == 1 and prof.air_defense_count == 0
    army = _slots([("battle_machine", "hero", 1), ("boxer_giant", "troop", 1), ("boxer_giant", "troop", 1),
                   ("sneaky_archer", "troop", 4), ("cannon_cart", "troop", 1)])
    plan = plan_bb_swaps(base, army)
    assert [(s.slot_index, s.from_unit, s.to_unit) for s in plan.swaps] == [
        (2, "boxer_giant", "baby_dragon"), (3, "sneaky_archer", "baby_dragon")]
    assert all(army[s.slot_index].kind != "hero" for s in plan.swaps)


def test_ground_heavy_base_swaps_dragons_into_tank_and_cannon():
    base = bb_base([det("AirBombs", 800, 400), det("Firecrackers", 1500, 300), det("Roaster", 1500, 700)])
    prof = analyze_base_threats(base)
    assert prof.recommended_style == "ground_heavy" and prof.air_threat > prof.ground_threat
    army = _slots([("battle_copter", "hero", 1), ("baby_dragon", "troop", 4), ("baby_dragon", "troop", 4),
                   ("sneaky_archer", "troop", 4)])
    plan = plan_bb_swaps(base, army)
    assert [(s.slot_index, s.to_unit) for s in plan.swaps] == [(2, "boxer_giant"), (3, "cannon_cart")]


def test_balanced_base_adds_tank_only_when_missing():
    base = bb_base([det("Cannon", 800, 400), det("ArcherTower", 1500, 300)])
    assert analyze_base_threats(base).recommended_style == "balanced"
    no_tank = _slots([("sneaky_archer", "troop", 4), ("sneaky_archer", "troop", 4), ("baby_dragon", "troop", 4)])
    plan = plan_bb_swaps(base, no_tank)
    assert [(s.slot_index, s.to_unit) for s in plan.swaps] == [(1, "boxer_giant")]
    with_tank = _slots([("boxer_giant", "troop", 1), ("sneaky_archer", "troop", 4), ("sneaky_archer", "troop", 4)])
    assert plan_bb_swaps(base, with_tank).swaps == []


def test_stage_2_and_heroes_never_swap():
    base = bb_base([det("Crusher", 800, 400)])
    army = _slots([("battle_machine", "hero", 1), ("boxer_giant", "troop", 1), ("boxer_giant", "troop", 1)])
    p2 = plan_bb_swaps(base, army, stage=2)
    assert p2.swaps == [] and p2.skipped_reason == "stage_2_no_swap"
    heroes = _slots([("battle_machine", "hero", 1), ("battle_copter", "hero", 1)])
    assert plan_bb_swaps(base, heroes).swaps == []


def _demo_plan(army) -> SwapPlan:
    prof = BaseThreatProfile(0.0, 6.0, 1, 0, "air_heavy", "tes")
    return SwapPlan(prof, [TroopSwapAction(1, army[1].name, "baby_dragon", "tes")])


@pytest.mark.parametrize("calibrated", [None, True, False])
def test_execute_uncalibrated_zero_taps(bb_frame, tmp_path, calibrated, caplog):
    army = _slots([("battle_machine", "hero", 1), ("boxer_giant", "troop", 1)])
    device = FakeDevice(frames=[bb_frame])
    vision = Mock()
    with caplog.at_level(logging.INFO, logger="builder_base.swapper"):
        plan, new_army, img = execute_bb_swaps(device, vision, _demo_plan(army), army, dry_run=False,
                                               swap_template_dir=tmp_path, calibrated=calibrated, image=bb_frame)
    assert (plan.executed, plan.skipped_reason) == (False, "swap_uncalibrated")
    assert new_army is army and img is bb_frame
    assert device.calls == [] and not vision.detect_army.called
    assert "menunggu kalibrasi 1 screenshot popup swap" in caplog.text
    assert sw.BB_SWAP_CALIBRATED is True


def test_shipped_swap_templates_manifest_sha256_and_no_hv_fp(bb_frame):
    manifest = sw.load_swap_manifest()
    assert manifest is not None and manifest["approved"] is True
    expected_units = {
        "raged_barbarian", "sneaky_archer", "boxer_giant",
        "beta_minion", "bomber", "baby_dragon", "cannon_cart",
    }
    assert expected_units.issubset(manifest["targets"])
    files_meta = manifest.get("files", {})
    profile = ScreenProfile(screen_size=(bb_frame.shape[1], bb_frame.shape[0]))
    region = sw._ref_rect(profile, manifest["popup_region"])
    for unit, fname in manifest["targets"].items():
        path = sw.BB_SWAP_TEMPLATE_DIR / fname
        assert path.is_file(), f"template swap tidak ada: {path}"
        tpl = cv2.imread(str(path))
        assert tpl is not None and tpl.ndim == 3 and tpl.shape[2] == 3
        h, w = tpl.shape[:2]
        assert w <= 150 and h <= 150, (unit, w, h)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert files_meta[fname]["sha256"] == sha
        score, _ = sw.match_in_region(bb_frame, tpl, region, profile)
        assert score < sw.BB_SWAP_MATCH_THRESHOLD, (unit, score)


def test_all_tank_army_swaps_for_balanced_and_ground_heavy():
    all_tanks = _slots([
        ("battle_machine", "hero", 1),
        ("boxer_giant", "troop", 1),
        ("boxer_giant", "troop", 1),
        ("boxer_giant", "troop", 1),
        ("boxer_giant", "troop", 1),
    ])
    balanced = bb_base([det("Crusher", 800, 400), det("MultiMortar", 1400, 700),
                        det("AirBombs", 1500, 300), det("Firecrackers", 1100, 600)])
    p_bal = plan_bb_swaps(balanced, all_tanks)
    assert [(s.slot_index, s.to_unit) for s in p_bal.swaps] == [(4, "cannon_cart"), (3, "baby_dragon")]
    ground_heavy = bb_base([det("AirBombs", 800, 400), det("Firecrackers", 1500, 300), det("Roaster", 1500, 700)])
    p_gnd = plan_bb_swaps(ground_heavy, all_tanks)
    assert [(s.slot_index, s.to_unit) for s in p_gnd.swaps] == [(4, "cannon_cart"), (3, "cannon_cart")]


def test_execute_dry_run_and_empty_plan_zero_taps(bb_frame, tmp_path):
    army = _slots([("battle_machine", "hero", 1), ("boxer_giant", "troop", 1)])
    device = FakeDevice(frames=[bb_frame])
    plan, _, _ = execute_bb_swaps(device, Mock(), _demo_plan(army), army, dry_run=True, calibrated=True,
                                  swap_template_dir=tmp_path)
    assert plan.skipped_reason == "dry_run"
    empty = SwapPlan(_demo_plan(army).profile, [])
    assert execute_bb_swaps(device, Mock(), empty, army, dry_run=False, calibrated=True)[0] is empty
    assert device.calls == []


def _calibrate(tmp_path: Path, template: np.ndarray, region, dismiss=(2300, 100)) -> None:
    cv2.imwrite(str(tmp_path / "baby_dragon.png"), template)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "approved": True, "popup_region": list(region), "dismiss": list(dismiss),
        "targets": {"baby_dragon": "baby_dragon.png"}}), encoding="utf-8")


def test_execute_calibrated_verified_swap_taps(bb_frame, tmp_path):
    # Template = crop ikon dari screenshot asli; popup = frame yang sama (FakeDevice).
    x, y, w, h = 1000, 300, 90, 90
    _calibrate(tmp_path, bb_frame[y:y + h, x:x + w].copy(), (800, 150, 500, 400))
    army = _slots([("battle_machine", "hero", 1), ("boxer_giant", "troop", 1)])
    swapped = _slots([("battle_machine", "hero", 1), ("baby_dragon", "troop", 4)])
    vision = Mock(detect_army=Mock(return_value=swapped))
    device = FakeDevice(frames=[bb_frame])
    plan, new_army, img = execute_bb_swaps(device, vision, _demo_plan(army), army, dry_run=False,
                                           calibrated=True, swap_template_dir=tmp_path, sleep=lambda s: None)
    profile = ScreenProfile(screen_size=device.screen_size())
    assert device.taps == [swap_button_pos(army[1], profile), (x + w // 2, y + h // 2)]
    assert (plan.executed, plan.skipped_reason) == (True, None)
    assert new_army == swapped and img is not None
    vision.detect_army.assert_called_once()


def test_execute_calibrated_target_not_found_never_blind_taps(bb_frame, tmp_path):
    other = cv2.imread(str(FIXTURE / "base_002.png"))
    _calibrate(tmp_path, other[300:390, 1000:1090].copy(), (0, 0, 300, 120))
    army = _slots([("battle_machine", "hero", 1), ("boxer_giant", "troop", 1)])
    device = FakeDevice(frames=[bb_frame])
    vision = Mock()
    plan, new_army, _ = execute_bb_swaps(device, vision, _demo_plan(army), army, dry_run=False,
                                         calibrated=True, swap_template_dir=tmp_path, sleep=lambda s: None)
    profile = ScreenProfile(screen_size=device.screen_size())
    assert device.taps == [swap_button_pos(army[1], profile), profile.to_screen((2300, 100))]
    assert (plan.executed, plan.skipped_reason) == (False, "swap_target_not_found")
    assert new_army is army and not vision.detect_army.called


# ---------- 5. Pipeline ----------

def _run(device, vision, tmp_path, **kw):
    clock = _Clock()
    return bbp.run_bb_once(device, vision, BBStrategy(use_llm=False), BBExecutor(debug_out=tmp_path),
                           debug_out=tmp_path, clock=clock, sleep=clock.sleep, **kw)


def _summary(result) -> dict:
    return json.loads(Path(result.summary_path).read_text(encoding="utf-8"))


def test_pipeline_records_stage_1_swaps_dry_run(bb_frame, tmp_path, monkeypatch):
    from builder_base.vision import BBVision

    army = _slots([("battle_machine", "hero", 1), ("boxer_giant", "troop", 1)])
    monkeypatch.setattr(bbp, "plan_bb_swaps", lambda base, a, **kw: _demo_plan(a))
    device = FakeDevice([bb_frame])
    result = _run(device, BBVision(), tmp_path)
    assert result.status == "completed" and device.taps == []
    swaps = _summary(result)["stage_1_swaps"]
    assert swaps["executed"] is False and swaps["skipped_reason"] == "dry_run"
    assert swaps["profile"]["recommended_style"] == "air_heavy"
    assert swaps["swaps"][0]["to_unit"] == "baby_dragon"
    assert army  # army demo tidak dipakai pipeline


def test_pipeline_swap_error_never_crashes_battle(bb_frame, tmp_path, monkeypatch):
    from builder_base.vision import BBVision

    def boom(*a, **k):
        raise RuntimeError("swap rusak")

    monkeypatch.setattr(bbp, "plan_bb_swaps", boom)
    result = _run(FakeDevice([bb_frame]), BBVision(), tmp_path)
    assert result.status == "completed" and result.stage_1_plan is not None
    assert "swap rusak" in _summary(result)["stage_1_swaps"]["error"]


def test_pipeline_real_plan_swaps_recorded(bb_frame, tmp_path):
    from builder_base.vision import BBVision

    result = _run(FakeDevice([bb_frame]), BBVision(), tmp_path)
    swaps = _summary(result)["stage_1_swaps"]
    assert set(swaps) == {"profile", "swaps", "executed", "skipped_reason"}
    assert swaps["executed"] is False


# ---------- T57: sebar lintas-camp baby_dragon (Tantrum always-on) ----------

CAMP_ARMY = [
    ("boxer_giant", "troop", 1),
    ("battle_machine", "hero", 1),
    ("cannon_cart", "troop", 1),
    ("baby_dragon", "troop", 1),
    ("baby_dragon_2", "troop", 1),
]


def _camp_points(plan: BattlePlan) -> dict[str, list[tuple[int, int]]]:
    out: dict[str, list[tuple[int, int]]] = {}
    for a in deploys(plan):
        if a.unit.startswith("baby_dragon"):
            out.setdefault(a.unit, []).append(a.pos)
    return out


def _min_camp_gap(points: dict[str, list[tuple[int, int]]]) -> float:
    camps = list(points.values())
    return min(math.dist(p, q) for i, a in enumerate(camps) for b in camps[i + 1:] for p in a for q in b)


def _assert_micro_ok(plan: BattlePlan, base, army) -> None:
    check_plan_invariants(plan, base, army)
    assert_no_ability_in_bursts(plan)
    last = max(a.t_ms for a in deploys(plan))
    for a in abilities(plan):
        if a.unit != "battle_machine":
            assert a.t_ms >= last + BB_MICRO_AFTER_LAST_DEPLOY_MS, a


@pytest.mark.parametrize("stage", [1, 2])
def test_rule_based_baby_dragon_camps_spread_end_to_end(stage):
    """bb_pro_live_2: baby_dragon + baby_dragon_2 (count=1) jatuh di 1 pixel -> Tantrum mati."""
    base, army = synergy_base(), bb_army(CAMP_ARMY)
    plan = bb_rule_based_plan(base, army, stage=stage)
    pts = _camp_points(plan)
    assert set(pts) == {"baby_dragon", "baby_dragon_2"}
    sides = {side_of(a) for a in deploys(plan) if a.unit.startswith("baby_dragon")}
    assert len(sides) == 1
    assert _min_camp_gap(pts) >= BB_BABY_DRAGON_CAMP_GAP_REF * ScreenProfile(base.screen_size).scale
    _assert_micro_ok(plan, base, army)
    assert_even_cannon_cycle(plan, BB_CC_TOGGLES)
    assert len(abilities(plan, "baby_dragon")) == 1 and len(abilities(plan, "baby_dragon_2")) == 1


@pytest.mark.parametrize("stage", [1, 2])
def test_llm_baby_dragon_camps_same_side_respread(stage):
    base, army = synergy_base(), bb_army(CAMP_ARMY)
    llm = MockLLM(pj([
        {"t_ms": 0, "type": "deploy", "unit": "boxer_giant", "side": "BR", "count": 1},
        {"t_ms": 400, "type": "deploy", "unit": "battle_machine", "side": "BR"},
        {"t_ms": 800, "type": "deploy", "unit": "cannon_cart", "side": "BR", "count": 1},
        {"t_ms": 1200, "type": "deploy", "unit": "baby_dragon", "side": "TR", "count": 1},
        {"t_ms": 1600, "type": "deploy", "unit": "baby_dragon_2", "side": "TR", "count": 1},
        {"t_ms": 6000, "type": "hero_ability", "unit": "cannon_cart"},
    ]))
    plan = BBStrategy(llm=llm).plan_stage(base, army, stage=stage)
    pts = _camp_points(plan)
    assert set(pts) == {"baby_dragon", "baby_dragon_2"}
    assert pts["baby_dragon"] != pts["baby_dragon_2"]
    assert _min_camp_gap(pts) >= BB_BABY_DRAGON_CAMP_GAP_REF * ScreenProfile(base.screen_size).scale
    _assert_micro_ok(plan, base, army)
    assert_even_cannon_cycle(plan, BB_CC_TOGGLES)


def test_three_baby_dragon_camps_distinct_spawn_points():
    base = bb_base()
    army = bb_army([("baby_dragon", "troop", 1), ("baby_dragon_2", "troop", 1), ("baby_dragon_3", "troop", 1)])
    ordered = side_spawns_sorted(usable_spawn_points(base, army), Side.TOP_LEFT)
    split = bb_split_camp_points(ordered, [(s.name, s.count) for s in army], base, army)
    anchors = [pairs[0][0].pos for pairs in split]
    assert anchors == [ordered[0].pos, ordered[len(ordered) // 2].pos, ordered[-1].pos]
    plan = bb_rule_based_plan(base, army)
    got = [p for ps in _camp_points(plan).values() for p in ps]
    assert len(got) == 3 and len(set(got)) == 3
    check_plan_invariants(plan, base, army)


def test_baby_dragon_camps_more_than_spawns_get_distinct_line_points():
    base = bb_base()
    army = bb_army([("baby_dragon", "troop", 1), ("baby_dragon_2", "troop", 1), ("baby_dragon_3", "troop", 1)])
    ordered = side_spawns_sorted(usable_spawn_points(base, army), Side.TOP_LEFT)[:2]
    split = bb_split_camp_points(ordered, [(s.name, s.count) for s in army], base, army)
    pts = [pairs[0][0].pos for pairs in split]
    assert len(set(pts)) == 3 and all(n == 1 for pairs in split for _, n in pairs)


def test_single_baby_dragon_camp_unchanged():
    base, army = bb_base(), bb_army([("baby_dragon", "troop", 4)])
    ordered = side_spawns_sorted(usable_spawn_points(base, army), Side.TOP_LEFT)
    assert bb_split_camp_points(ordered, [("baby_dragon", 4)], base, army) == [
        bb_spread_targets(ordered, 4, base, army, unit="baby_dragon")]


# ---------- T57: swapper memakai 7 troop terkalibrasi ----------

CALIBRATED_UNITS = {"raged_barbarian", "sneaky_archer", "boxer_giant", "beta_minion", "bomber",
                    "baby_dragon", "cannon_cart"}


def _assert_swap_rules(plan: SwapPlan, army) -> None:
    assert len(plan.swaps) <= sw.BB_SWAP_MAX_PER_BATTLE
    assert len({s.slot_index for s in plan.swaps}) == len(plan.swaps)
    for s in plan.swaps:
        assert army[s.slot_index].kind == "troop" and s.to_unit in CALIBRATED_UNITS


def test_air_heavy_swaps_raged_barbarian_first_then_bomber_with_tank():
    base = bb_base([det("Crusher", 800, 400), det("DoubleCannon", 1500, 300), det("MultiMortar", 1500, 700)])
    army = _slots([("battle_machine", "hero", 1), ("boxer_giant", "troop", 1), ("bomber", "troop", 2),
                   ("raged_barbarian", "troop", 4), ("beta_minion", "troop", 6)])
    plan = plan_bb_swaps(base, army)
    _assert_swap_rules(plan, army)
    assert [(s.slot_index, s.from_unit, s.to_unit) for s in plan.swaps] == [
        (3, "raged_barbarian", "baby_dragon"), (2, "bomber", "baby_dragon")]
    no_tank = _slots([("bomber", "troop", 2), ("beta_minion", "troop", 6)])
    assert plan_bb_swaps(base, no_tank).swaps == []  # bomber tetap: tidak ada tank pemimpin


def test_ground_heavy_swaps_beta_minion_and_raged_barbarian():
    base = bb_base([det("AirBombs", 800, 400), det("Firecrackers", 1500, 300), det("Roaster", 1500, 700)])
    army = _slots([("battle_copter", "hero", 1), ("bomber", "troop", 2), ("beta_minion", "troop", 6),
                   ("raged_barbarian", "troop", 4)])
    plan = plan_bb_swaps(base, army)
    _assert_swap_rules(plan, army)
    assert [(s.slot_index, s.from_unit, s.to_unit) for s in plan.swaps] == [
        (2, "beta_minion", "boxer_giant"), (3, "raged_barbarian", "cannon_cart")]


def test_balanced_no_tank_raged_barbarian_becomes_boxer_and_duplicate_bomber():
    base = bb_base([det("Cannon", 800, 400), det("ArcherTower", 1500, 300)])
    army = _slots([("raged_barbarian", "troop", 4), ("beta_minion", "troop", 6), ("bomber", "troop", 2)])
    plan = plan_bb_swaps(base, army)
    _assert_swap_rules(plan, army)
    assert [(s.slot_index, s.to_unit) for s in plan.swaps] == [(0, "boxer_giant")]
    bombers = _slots([("boxer_giant", "troop", 1), ("bomber", "troop", 2), ("bomber", "troop", 2)])
    plan = plan_bb_swaps(base, bombers)
    _assert_swap_rules(plan, bombers)
    assert [(s.slot_index, s.to_unit) for s in plan.swaps] == [(2, "cannon_cart")]
    assert plan_bb_swaps(base, bombers, stage=2).swaps == []
