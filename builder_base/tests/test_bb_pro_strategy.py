"""T52: Builder Base pro-player strategy, deploy tanpa interleave, troop ability otomatis, memori."""

from __future__ import annotations

import itertools
import json
import math

from builder_base import config
from builder_base.catalog import ability_delay_ms
from builder_base.contracts import BBBattleContext
from builder_base.strategy import (BB_CC_TOGGLES, BB_MICRO_AFTER_LAST_DEPLOY_MS, BBStrategy, bb_rule_based_plan,
                                   cannon_cart_toggle_times, bb_score_sides, bb_spread_targets,
                                   build_bb_messages, parse_bb_plan, pick_bb_side, pick_flank_side,
                                   pick_pro_side)
from builder_base.tests.test_bb_catalog_strategy import (MockLLM, bb_army, bb_base, check_plan_invariants,
                                                         det, pj)
from core.contracts import Action, BattlePlan, Side
from strategy.geometry import SIDE_ABBR, side_spawns_sorted, usable_spawn_points

PRO_ARMY = [
    ("boxer_giant", "troop", 1),
    ("sneaky_archer", "troop", 4),
    ("baby_dragon", "troop", 4),
    ("cannon_cart", "troop", 1),
    ("battle_machine", "hero", 1),
]
STAGGER_MS = 1000  # gelombang Sneaky Archer yang disengaja dipisah >= 1 detik


# ---------- Helper ----------

def deploys(plan: BattlePlan) -> list[Action]:
    return [a for a in plan.actions if a.type == "deploy"]


def runs(plan: BattlePlan) -> list[tuple[str, list[Action]]]:
    """Burst deploy: tap berurutan unit sama yang berjarak tepat BB_SPREAD_STEP_MS."""
    out: list[tuple[str, list[Action]]] = []
    for a in deploys(plan):
        if out and out[-1][0] == a.unit and a.t_ms - out[-1][1][-1].t_ms == config.BB_SPREAD_STEP_MS:
            out[-1][1].append(a)
        else:
            out.append((a.unit, [a]))
    return out


def assert_no_interleave(plan: BattlePlan, fast: bool = False) -> None:
    switch = config.BB_FAST_UNIT_SWITCH_GAP_MS if fast else config.BB_UNIT_SWITCH_GAP_MS
    rs = runs(plan)
    seen: dict[str, list[Action]] = {}
    for k, (unit, acts) in enumerate(rs):
        if unit in seen:  # unit muncul lagi -> wajib gelombang yang disengaja (>= 1 dtk)
            assert acts[0].t_ms - seen[unit][-1].t_ms >= STAGGER_MS, (unit, [(a.unit, a.t_ms) for a in deploys(plan)])
        seen.setdefault(unit, []).extend(acts)
        for a, b in zip(acts, acts[1:]):
            assert b.t_ms - a.t_ms == config.BB_SPREAD_STEP_MS
        if k:
            assert acts[0].t_ms >= rs[k - 1][1][-1].t_ms + switch
    times = [a.t_ms for a in deploys(plan)]
    assert len(times) == len(set(times)), "dua tap deploy di waktu yang sama"


def deploy_end(plan: BattlePlan, unit: str) -> int:
    return max(a.t_ms for a in deploys(plan) if a.unit == unit)


def abilities(plan: BattlePlan, unit: str) -> list[int]:
    return [a.t_ms for a in plan.actions if a.type == "hero_ability" and a.unit == unit]


def side_of(a: Action) -> str:
    return a.note.split("sisi ")[1].split()[0]


def min_pair_dist(points) -> float:
    return min(math.dist(p, q) for p, q in itertools.combinations(points, 2))


def tight_llm(units_counts, side="TL", step=400) -> str:
    acts = []
    for k, (unit, count) in enumerate(units_counts):
        a = {"t_ms": k * step, "type": "deploy", "unit": unit, "side": side}
        if count is not None:
            a["count"] = count
        acts.append(a)
    return pj(acts)


# ---------- 1. Tanpa interleave ----------

def test_llm_bb_live_2_unknown_troops_no_interleave():
    """bb_live_2: troop_2 (4x) & troop_3 (4x) dulu saling selang-seling."""
    base = bb_base()
    army = bb_army([("unknown_troop_2", "troop", 4), ("unknown_troop_3", "troop", 4),
                    ("unknown_hero_1", "hero", 1)])
    llm = MockLLM(pj([
        {"t_ms": 0, "type": "deploy", "unit": "unknown_troop_2", "side": "TL", "count": 4},
        {"t_ms": 400, "type": "deploy", "unit": "unknown_troop_3", "side": "TL", "count": 4},
        {"t_ms": 800, "type": "deploy", "unit": "unknown_hero_1", "side": "TL"},
    ]))
    s = BBStrategy(llm=llm)
    plan = s.plan_attack(base, army)
    assert s.last_fallback_reason is None
    check_plan_invariants(plan, base, army)
    assert_no_interleave(plan)
    assert [u for u, _ in runs(plan)] == ["unknown_troop_2", "unknown_troop_3", "unknown_hero_1"]
    notes = [a.note for a in deploys(plan)][:8]
    assert notes[3].endswith("4/4") and notes[4].endswith("1/4")
    # count total tetap
    for slot in army:
        assert sum(a.count for a in deploys(plan) if a.unit == slot.name) == slot.count


def test_llm_tight_pro_army_no_interleave_and_counts():
    base, army = bb_base(), bb_army(PRO_ARMY)
    llm = MockLLM(tight_llm([("boxer_giant", 1), ("sneaky_archer", 4), ("baby_dragon", 4),
                             ("cannon_cart", 1), ("battle_machine", None)]))
    s = BBStrategy(llm=llm)
    plan = s.plan_attack(base, army)
    assert s.last_fallback_reason is None
    check_plan_invariants(plan, base, army)
    assert_no_interleave(plan)
    for slot in army:
        assert sum(a.count for a in deploys(plan) if a.unit == slot.name) == slot.count
    assert deploys(plan)[0].unit == "boxer_giant" and deploys(plan)[0].t_ms == 0


def test_rule_based_pro_army_no_interleave():
    base, army = bb_base(), bb_army(PRO_ARMY)
    plan = bb_rule_based_plan(base, army)
    check_plan_invariants(plan, base, army)
    assert_no_interleave(plan)
    for slot in army:
        assert sum(a.count for a in deploys(plan) if a.unit == slot.name) == slot.count


def test_rule_based_fast_deploy_no_interleave():
    base, army = bb_base(), bb_army(PRO_ARMY + [("unknown_troop_1", "troop", 6)])
    plan = bb_rule_based_plan(base, army, BBBattleContext(fast_deploy=True))
    check_plan_invariants(plan, base, army)
    assert_no_interleave(plan, fast=True)
    assert len(runs(plan)) == 6  # fast: sneaky 1 gelombang


def test_llm_same_t_ms_all_units_serialized_fast():
    base = bb_base()
    army = bb_army([("raged_barbarian", "troop", 4), ("beta_minion", "troop", 4), ("bomber", "troop", 2)])
    acts = [{"t_ms": 0, "type": "deploy", "unit": u, "side": "BR", "count": c}
            for u, c in (("raged_barbarian", 4), ("beta_minion", 4), ("bomber", 2))]
    parsed = parse_bb_plan(pj(acts), base, army, usable_spawn_points(base, army), BBBattleContext(fast_deploy=True))
    plan = BattlePlan(parsed.actions)
    assert_no_interleave(plan, fast=True)
    starts = [acts[0].t_ms for _, acts in runs(plan)]
    assert starts == [0, 3 * config.BB_SPREAD_STEP_MS + config.BB_FAST_UNIT_SWITCH_GAP_MS,
                      6 * config.BB_SPREAD_STEP_MS + 2 * config.BB_FAST_UNIT_SWITCH_GAP_MS]


def test_llm_well_spaced_plan_kept_as_is():
    base = bb_base()
    army = bb_army([("raged_barbarian", "troop", 2), ("beta_minion", "troop", 2)])
    acts = [{"t_ms": 0, "type": "deploy", "unit": "raged_barbarian", "side": "TL", "count": 2},
            {"t_ms": 2000, "type": "deploy", "unit": "beta_minion", "side": "TL", "count": 2}]
    parsed = parse_bb_plan(pj(acts), base, army, usable_spawn_points(base, army))
    assert [a.t_ms for a in parsed.actions if a.type == "deploy"] == [0, 180, 2000, 2180]


# ---------- 2. Troop ability otomatis ----------

def test_llm_auto_troop_ability_known_and_unknown_single():
    base = bb_base()
    army = bb_army([("boxer_giant", "troop", 1), ("unknown_troop_1", "troop", 1), ("unknown_troop_2", "troop", 3),
                    ("cannon_cart", "troop", 1), ("raged_barbarian", "troop", 4)])
    llm = MockLLM(tight_llm([("boxer_giant", 1), ("unknown_troop_1", 1), ("unknown_troop_2", 3),
                             ("cannon_cart", 1), ("raged_barbarian", 4)]))
    s = BBStrategy(llm=llm)
    plan = s.plan_attack(base, army)
    check_plan_invariants(plan, base, army)
    assert_no_interleave(plan)
    last = max(a.t_ms for a in deploys(plan))
    # T56: ability troop >= max(akhir deploy unit + delay pro, deploy terakhir + 800 ms).
    assert abilities(plan, "boxer_giant") == [max(deploy_end(plan, "boxer_giant") + 4000,
                                                  last + BB_MICRO_AFTER_LAST_DEPLOY_MS)]
    assert abilities(plan, "cannon_cart") == cannon_cart_toggle_times(0, deploy_end(plan, "cannon_cart"), last, False)
    assert len(abilities(plan, "cannon_cart")) == BB_CC_TOGGLES
    assert abilities(plan, "unknown_troop_1") == [max(deploy_end(plan, "unknown_troop_1")
                                                      + config.BB_TROOP_ABILITY_DEFAULT_DELAY_MS,
                                                      last + BB_MICRO_AFTER_LAST_DEPLOY_MS)]
    assert abilities(plan, "unknown_troop_2") == []   # count > 1: camp generik, tanpa ability
    assert abilities(plan, "raged_barbarian") == []   # pasif
    payload = json.loads(llm.calls[0][0][1]["content"])
    assert "unknown_troop_1" in payload["ability"] and "unknown_troop_2" not in payload["ability"]


def test_rule_auto_troop_ability_unknown_single_camp():
    base = bb_base()
    army = bb_army([("unknown_troop_1", "troop", 1), ("unknown_troop_2", "troop", 5), ("unknown_hero_1", "hero", 1)])
    plan = bb_rule_based_plan(base, army)
    check_plan_invariants(plan, base, army)
    t = abilities(plan, "unknown_troop_1")
    assert t == [deploy_end(plan, "unknown_troop_1") + config.BB_TROOP_ABILITY_DEFAULT_DELAY_MS]
    assert abilities(plan, "unknown_troop_2") == []
    assert len(abilities(plan, "unknown_hero_1")) == config.BB_HERO_MAX_ABILITY_USES_PER_STAGE


def test_llm_ability_not_duplicated_and_shifted_after_serialized_deploy():
    base = bb_base()
    army = bb_army([("raged_barbarian", "troop", 4), ("boxer_giant", "troop", 1), ("battle_machine", "hero", 1)])
    llm = MockLLM(pj([
        {"t_ms": 0, "type": "deploy", "unit": "raged_barbarian", "side": "TL", "count": 4},
        {"t_ms": 100, "type": "deploy", "unit": "boxer_giant", "side": "TL", "count": 1},
        {"t_ms": 100, "type": "hero_ability", "unit": "boxer_giant"},     # == deploy LLM, < deploy final
        {"t_ms": 200, "type": "deploy", "unit": "battle_machine", "side": "TL"},
        {"t_ms": 200, "type": "hero_ability", "unit": "battle_machine"},
        {"t_ms": 15200, "type": "hero_ability", "unit": "battle_machine"},
    ]))
    s = BBStrategy(llm=llm)
    plan = s.plan_attack(base, army)
    check_plan_invariants(plan, base, army)
    assert_no_interleave(plan)
    box = abilities(plan, "boxer_giant")
    assert len(box) == 1 and box[0] >= deploy_end(plan, "boxer_giant")
    bm = abilities(plan, "battle_machine")
    assert len(bm) == config.BB_HERO_MAX_ABILITY_USES_PER_STAGE and bm[0] >= deploy_end(plan, "battle_machine")
    assert all(b - a >= config.BB_HERO_ABILITY_RECHARGE_MS for a, b in zip(bm, bm[1:]))
    # urutan aksi pada t sama: deploy sebelum ability
    for a in plan.actions:
        if a.type == "hero_ability":
            assert plan.actions.index(a) > max(plan.actions.index(d) for d in deploys(plan) if d.unit == a.unit)


def test_abilities_strictly_after_deploy_end_rule_based():
    base, army = bb_base(), bb_army(PRO_ARMY)
    plan = bb_rule_based_plan(base, army)
    last = max(a.t_ms for a in deploys(plan))
    for unit, delay in (("boxer_giant", 4000), ("baby_dragon", 4200)):
        t = abilities(plan, unit)
        assert len(t) == 1 and t[0] == max(deploy_end(plan, unit) + delay, last + BB_MICRO_AFTER_LAST_DEPLOY_MS)
        assert t[0] >= deploy_end(plan, unit) + ability_delay_ms(unit)
    cc = abilities(plan, "cannon_cart")
    assert len(cc) == BB_CC_TOGGLES and cc[0] >= deploy_end(plan, "cannon_cart") + 4500
    assert abilities(plan, "sneaky_archer") == []
    hero_start = min(a.t_ms for a in deploys(plan) if a.unit == "battle_machine")
    assert abilities(plan, "battle_machine")[0] >= hero_start + config.BB_HERO_FIRST_ABILITY_DELAY_MS
    assert all(a.t_ms <= config.BB_MAX_T_MS for a in plan.actions)


# ---------- 3. Pemilihan sisi pro ----------

GROUND_ARMY = [("boxer_giant", "troop", 2), ("raged_barbarian", "troop", 4), ("battle_machine", "hero", 1)]
AIR_ARMY = [("baby_dragon", "troop", 4), ("beta_minion", "troop", 6), ("battle_copter", "hero", 1)]


def _with_bh(base, x, y):
    base.town_hall = det("BuilderHall", x, y)
    base.core_center = None
    return base


def test_ground_side_avoids_crusher_and_prefers_builder_hall():
    # Crusher di sudut atas (TL dapat threat, TR dekat Crusher), BH condong ke BR.
    base = _with_bh(bb_base([det("Crusher", 1200, 250)]), 1300, 600)
    army = bb_army(GROUND_ARMY)
    spawns = usable_spawn_points(base, army)
    scores = bb_score_sides(base, spawns, air=False)
    assert scores[Side.TOP_RIGHT] > scores[Side.BOTTOM_RIGHT]
    assert pick_bb_side(base, army) == Side.TOP_RIGHT  # versi lama: hanya threat + urutan
    assert pick_pro_side(base, spawns, air=False) == Side.BOTTOM_RIGHT
    plan = bb_rule_based_plan(base, army)
    assert "BOTTOM_RIGHT" in plan.reasoning
    assert {side_of(a) for a in deploys(plan) if a.unit == "boxer_giant"} == {"BR"}


def test_air_side_avoids_air_bombs_and_firecrackers():
    base = _with_bh(bb_base([det("AirBombs", 1200, 750), det("Crusher", 1000, 300)]), 1100, 400)
    army = bb_army(AIR_ARMY)
    spawns = usable_spawn_points(base, army)
    side = pick_pro_side(base, spawns, air=True)
    assert side == Side.TOP_LEFT  # Crusher tidak menembak udara, dekat BH, jauh dari Air Bombs
    base2 = _with_bh(bb_base([det("Firecrackers", 900, 300), det("AirBombs", 1050, 250)]), 1200, 500)
    side2 = pick_pro_side(base2, usable_spawn_points(base2, army), air=True)
    assert side2 not in (Side.TOP_LEFT,)
    plan = bb_rule_based_plan(base2, army)
    assert all(side_of(a) != "TL" for a in deploys(plan) if a.unit == "baby_dragon")


def test_weak_side_still_wins():
    base = _with_bh(bb_base([det("Crusher", 1200, 250)], weak_side=Side.TOP_LEFT), 1300, 600)
    assert pick_pro_side(base, usable_spawn_points(base, bb_army(GROUND_ARMY)), air=False) == Side.TOP_LEFT


def test_two_side_funnel_rule_based():
    # T56: tank + hero + cannon_cart + sneaky_archer push bareng; baby_dragon flank udara tetangga.
    base, army = bb_base(), bb_army(PRO_ARMY)
    plan = bb_rule_based_plan(base, army)
    entry = {side_of(a) for a in deploys(plan)
             if a.unit in ("boxer_giant", "battle_machine", "cannon_cart", "sneaky_archer")}
    air = {side_of(a) for a in deploys(plan) if a.unit == "baby_dragon"}
    assert len(entry) == 1 and len(air) == 1 and entry != air
    abbr_side = {v: k for k, v in SIDE_ABBR.items()}
    (e,), (f,) = entry, air
    assert abbr_side[f] in (Side.TOP_RIGHT, Side.BOTTOM_LEFT, Side.BOTTOM_RIGHT, Side.TOP_LEFT)
    assert f"flank DPS udara {f}" in plan.reasoning


def test_no_funnel_when_flank_more_dangerous_or_small_army():
    # Crusher dekat kedua tetangga BR? -> letakkan Crusher di TR & BL sehingga flank ditolak.
    base = bb_base([det("Crusher", 1500, 290), det("Crusher", 900, 710)])
    army = bb_army([("boxer_giant", "troop", 1), ("sneaky_archer", "troop", 4), ("cannon_cart", "troop", 1),
                    ("battle_machine", "hero", 1)])
    spawns = usable_spawn_points(base, army)
    side = pick_pro_side(base, spawns, air=False)
    assert side in (Side.TOP_LEFT, Side.BOTTOM_RIGHT)
    assert pick_flank_side(base, spawns, side, air=False) is None
    plan = bb_rule_based_plan(base, army)
    assert len({side_of(a) for a in deploys(plan)}) == 1 and "flank" not in plan.reasoning
    small = bb_army([("boxer_giant", "troop", 1), ("sneaky_archer", "troop", 4)])
    assert len({side_of(a) for a in deploys(bb_rule_based_plan(bb_base(), small))}) == 1


# ---------- 3b. Pola sebar per unit ----------

def test_baby_dragon_wide_tantrum_spacing():
    base, army = bb_base(), bb_army(AIR_ARMY)
    ordered = side_spawns_sorted(usable_spawn_points(base, army), Side.TOP_LEFT)
    tight = [sp.pos for sp, _ in bb_spread_targets(ordered, 4, base, army)]
    wide = [sp.pos for sp, _ in bb_spread_targets(ordered, 4, base, army, unit="baby_dragon")]
    assert len(wide) == 4 and min_pair_dist(wide) > min_pair_dist(tight) * 1.2
    plan = bb_rule_based_plan(base, army)
    pts = [a.pos for a in deploys(plan) if a.unit == "baby_dragon"]
    assert len(pts) == 4 and min_pair_dist(pts) > min_pair_dist(tight)


def test_sneaky_archer_cloak_waves_normal_and_fast():
    base, army = bb_base(), bb_army([("sneaky_archer", "troop", 4), ("raged_barbarian", "troop", 2)])
    plan = bb_rule_based_plan(base, army)
    waves = [acts for u, acts in runs(plan) if u == "sneaky_archer"]
    assert len(waves) == 2
    assert waves[1][0].t_ms - waves[0][-1].t_ms >= config.BB_SNEAKY_WAVE_GAP_MS
    assert sum(a.count for w in waves for a in w) == 4
    assert_no_interleave(plan)
    fast = bb_rule_based_plan(base, army, BBBattleContext(fast_deploy=True))
    assert len([1 for u, _ in runs(fast) if u == "sneaky_archer"]) == 1
    small = bb_rule_based_plan(base, bb_army([("sneaky_archer", "troop", 3)]))
    assert len(runs(small)) == 1


def test_sneaky_archer_waves_in_llm_plan():
    base, army = bb_base(), bb_army([("sneaky_archer", "troop", 4), ("bomber", "troop", 2)])
    acts = [{"t_ms": 0, "type": "deploy", "unit": "sneaky_archer", "side": "TL", "count": 4},
            {"t_ms": 400, "type": "deploy", "unit": "bomber", "side": "TL", "count": 2}]
    parsed = parse_bb_plan(pj(acts), base, army, usable_spawn_points(base, army))
    plan = BattlePlan(parsed.actions)
    assert_no_interleave(plan)
    waves = [acts for u, acts in runs(plan) if u == "sneaky_archer"]
    assert len(waves) == 2 and waves[1][0].t_ms - waves[0][-1].t_ms >= config.BB_SNEAKY_WAVE_GAP_MS
    assert [a.note.split()[-1] for w in waves for a in w] == ["1/4", "2/4", "3/4", "4/4"]


def test_cannon_cart_trails_tank_and_boxer_leads():
    base, army = bb_base(), bb_army([("cannon_cart", "troop", 1), ("boxer_giant", "troop", 1)])
    acts = [{"t_ms": 0, "type": "deploy", "unit": "cannon_cart", "side": "TL", "count": 1},
            {"t_ms": 0, "type": "deploy", "unit": "boxer_giant", "side": "TL", "count": 1}]
    parsed = parse_bb_plan(pj(acts), base, army, usable_spawn_points(base, army))
    plan = BattlePlan(parsed.actions)
    assert deploys(plan)[0].unit == "boxer_giant" and deploys(plan)[0].t_ms == 0
    cc = min(a.t_ms for a in deploys(plan) if a.unit == "cannon_cart")
    assert cc >= deploy_end(plan, "boxer_giant") + config.BB_CANNON_CART_TRAIL_MS
    assert len(abilities(plan, "cannon_cart")) == BB_CC_TOGGLES and len(abilities(plan, "boxer_giant")) == 1
    rule = bb_rule_based_plan(base, army)  # boxer di urutan army ke-2 tetap memimpin
    assert deploys(rule)[0].unit == "boxer_giant" and deploys(rule)[0].t_ms == 0


# ---------- 4. Prompt pro + memori ----------

class FakeMemory:
    def __init__(self, block="MEMO: terakhir menang 3 bintang dari BR", exc=None):
        self.block, self.exc, self.calls = block, exc, []

    def recall_for_prompt(self, mode, base, army, *, stage=1, **kw):
        self.calls.append((mode, base, army, stage))
        if self.exc:
            raise self.exc
        return self.block


GOOD = pj([{"t_ms": 0, "type": "deploy", "unit": "boxer_giant", "side": "TL", "count": 1},
           {"t_ms": 400, "type": "deploy", "unit": "battle_machine", "side": "TL"}])


def test_memory_recall_injected_into_prompt():
    base, army = bb_base(), bb_army([("boxer_giant", "troop", 1), ("battle_machine", "hero", 1)])
    mem, llm = FakeMemory(), MockLLM(GOOD)
    s = BBStrategy(llm=llm, memory=mem)
    plan = s.plan_stage(base, army, stage=2)
    assert s.last_fallback_reason is None and plan.reasoning.startswith("BB stage 2")
    assert len(mem.calls) == 1
    mode, b, a, stage = mem.calls[0]
    assert mode == "builder" and b is base and a is army and stage == 2
    system = llm.calls[0][0][0]["content"]
    assert "MEMO: terakhir menang 3 bintang dari BR" in system and "Memori" in system
    json.loads(llm.calls[0][0][1]["content"])  # payload tetap JSON murni
    assert s.last_memory_block == mem.block


def test_memory_errors_are_safe():
    base, army = bb_base(), bb_army([("boxer_giant", "troop", 1), ("battle_machine", "hero", 1)])
    for mem in (FakeMemory(exc=RuntimeError("db rusak")), object(), FakeMemory(block=None), FakeMemory(block="")):
        llm = MockLLM(GOOD)
        s = BBStrategy(llm=llm, memory=mem)
        plan = s.plan_attack(base, army)
        assert s.last_fallback_reason is None
        assert "Memori" not in llm.calls[0][0][0]["content"]
        assert any(a.type == "deploy" for a in plan.actions)
    llm = MockLLM(GOOD)
    BBStrategy(llm=llm).plan_attack(base, army)  # default memory=None
    assert "Memori" not in llm.calls[0][0][0]["content"]


def test_memory_block_capped():
    base, army = bb_base(), bb_army([("boxer_giant", "troop", 1)])
    msgs = build_bb_messages(base, army, usable_spawn_points(base, army), memory_block="x" * 5000)
    assert msgs[0]["content"].count("x" * 10) and "x" * (config.BB_MEMORY_MAX_CHARS + 1) not in msgs[0]["content"]


def test_pro_prompt_and_payload():
    base = _with_bh(bb_base([det("Crusher", 1200, 250)]), 1300, 600)
    army = bb_army(PRO_ARMY)
    msgs = build_bb_messages(base, army, usable_spawn_points(base, army))
    system = msgs[0]["content"]
    for kw in ("Crusher", "Air Bombs", "Funnel 2 sisi", "baby_dragon", "sneaky_archer", "tumpang tindih",
               "Stage 2", "BUILDER BASE", "TIDAK ADA spell"):
        assert kw in system, kw
    payload = json.loads(msgs[1]["content"])
    assert payload["pro"]["entry"] == "BR"
    assert payload["pro"].get("flank") in ("TR", "BL")
    assert sorted(payload["ability"]) == ["baby_dragon", "boxer_giant", "cannon_cart"]
