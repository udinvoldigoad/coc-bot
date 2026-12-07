"""Test Builder Base: katalog APK 19.32.4, pemilihan sisi, rule-based, dan BBStrategy (mock LLM)."""

from __future__ import annotations

import json
import time

import pytest

from builder_base import config
from builder_base.catalog import (BB_BUILDINGS, BB_HEROES, BB_TROOPS, ability_delay_ms, bb_deploy_wave,
                                  has_active_ability, is_air_army, lookup_bb_building, lookup_bb_unit)
from builder_base.contracts import BBBattleContext, BBStrategyProtocol, BBUnitInfo
from builder_base.strategy import (BBStrategy, bb_rule_based_plan, bb_side_threats, build_bb_messages,
                                   parse_bb_plan, pick_bb_side)
from core.contracts import (Action, ArmySlot, BaseAnalysis, BattlePlan, BBox, Corner, Detection,
                            ScreenProfile, Side, SpawnPoint, Strategy)
from strategy.geometry import usable_spawn_points
from strategy.hud import SafeZone
from strategy.parse import PlanError

SCREEN = (2400, 1080)

# ---------- Data uji (sintetis, koordinat referensi 2400x1080) ----------

_SPAWNS = {
    Side.TOP_LEFT: [(700, 430), (800, 360), (900, 290), (1000, 220), (1100, 150)],
    Side.TOP_RIGHT: [(1300, 150), (1400, 220), (1500, 290), (1600, 360), (1700, 430)],
    Side.BOTTOM_LEFT: [(700, 570), (800, 640), (900, 710), (1000, 780), (1100, 850)],
    Side.BOTTOM_RIGHT: [(1300, 850), (1400, 780), (1500, 710), (1600, 640), (1700, 570)],
}


def det(label: str, x: int, y: int) -> Detection:
    return Detection(label, BBox(x - 30, y - 30, 60, 60), 0.9)


def bb_base(defenses=(), weak_side=None, hidden_bottom=False) -> BaseAnalysis:
    spawns = []
    for side, pts in _SPAWNS.items():
        for p in pts:
            spawns.append(SpawnPoint(len(spawns), p, side))
    return BaseAnalysis(
        screen_size=SCREEN, town_hall=det("BuilderHall", 1200, 500), zoom_ok=True,
        hidden_bottom=hidden_bottom, defenses=list(defenses), spawn_points=spawns,
        core_center=(1200, 500), weak_side=weak_side,
    )


def bb_army(entries) -> list[ArmySlot]:
    profile = ScreenProfile(SCREEN)
    return [ArmySlot(name, kind, count, profile.to_screen((200 + i * 150, 1000), Corner.BOTTOM_LEFT), ready)
            for i, (name, kind, count, *rest) in enumerate(entries) for ready in [rest[0] if rest else True]]


STAGE1_ARMY = [
    ("cannon_cart", "troop", 2),
    ("beta_minion", "troop", 6),
    ("bomber", "troop", 2),
    ("battle_machine", "hero", 1),
    ("boxer_giant", "troop", 2),
    ("raged_barbarian", "troop", 4),
]


def first_t(plan: BattlePlan, unit: str, typ: str = "deploy") -> int:
    return min(a.t_ms for a in plan.actions if a.unit == unit and a.type == typ)


def check_plan_invariants(plan: BattlePlan, base: BaseAnalysis, army: list[ArmySlot]) -> None:
    times = [a.t_ms for a in plan.actions]
    assert times == sorted(times)
    ends = [a for a in plan.actions if a.type == "end"]
    assert len(ends) == 1 and plan.actions[-1].type == "end"
    assert all(a.type != "spell" for a in plan.actions)
    zone = SafeZone(base, army)
    for a in plan.actions:
        if a.type == "deploy":
            assert zone.valid(a.pos), (a, "di HUD/luar layar")


# ---------- Katalog ----------

APK_TROOPS = {
    "BB Raged Barbarian", "BB Sneaky Archer", "BB Boxer Giant", "BB Beta Minion", "BB Bomber",
    "BB Baby Dragon", "BB Cannon Cart", "BB Night Witch", "BB Drop Ship", "BB Power PEKKA",
    "BB Hog Glider", "BB Electrofire Wizard",
}
APK_ACTIVE = {
    "boxer_giant": "Boxer Giant Block", "bomber": "Bomber Bouncing Bomb",
    "baby_dragon": "Baby Dragon Flaming Sneeze", "cannon_cart": "Cannon Cart Mortar Mode",
    "night_witch": "Night Witch Bat Bomb", "drop_ship": "Drop Ship Bomb",
    "power_pekka": "Power PEKKA Overcharge", "electrofire_wizard": "Wizard Lightning Mode",
}
APK_PASSIVE = {"raged_barbarian", "sneaky_archer", "beta_minion", "hog_glider"}
APK_BUILDINGS = {
    "BB Builder Hall", "BB Gold Storage", "BB Elixir Storage", "BB Gold Mine", "BB Elixir Collector",
    "BB Army Camp", "BB Reinforcement Camp", "BB Star Laboratory", "BB Barracks", "BB OTTOs Outpost",
    "BB Healing Hut", "BB BOB Control", "BB Gem Mine", "BB Clock Tower", "BB Battle Machine Altar",
    "BB Battle Copter Altar", "BB Wall", "BB Cannon", "BB Archer Tower", "BB Double Cannon",
    "BB Firecrackers", "BB Crusher", "BB Hidden Tesla", "BB Guard Post", "BB Air Bombs",
    "BB Multi Mortar", "BB Roaster", "BB Giant Cannon", "BB Mega Tesla", "BB Lava Launcher",
    "BB X-Bow", "BB Builders Hut",
}


def test_config_provenance():
    assert config.BB_DATA_VERIFIED_LIVE is False
    assert config.BB_SOURCE_APK_VERSION == "19.32.4"
    assert config.BB_ASSET_FINGERPRINT == "19.32.2"
    assert config.BB_LLM_MAX_ACTIONS == 18 and config.BB_SPREAD_MAX_POINTS == 4
    assert config.BB_MAX_T_MS == 180_000 and config.BB_MAX_HERO_SLOTS == 2
    assert config.BB_HERO_MAX_ABILITY_USES_PER_STAGE == 10 and config.BB_MAX_STAGE == 2


def test_catalog_troops_match_apk():
    assert len(BB_TROOPS) == 12
    assert {u.internal_name for u in BB_TROOPS} == APK_TROOPS
    assert all(u.kind == "troop" for u in BB_TROOPS)
    active = {u.name: u.ability_name for u in BB_TROOPS if u.has_active_ability}
    assert active == APK_ACTIVE
    assert {u.name for u in BB_TROOPS if not u.has_active_ability} == APK_PASSIVE
    assert len({u.name for u in BB_TROOPS}) == 12


@pytest.mark.parametrize("name,movement,target,role,wave,housing", [
    ("raged_barbarian", "ground", "any", "swarm", 0, 4),
    ("sneaky_archer", "ground", "any", "ranged_dps", 2, 3),
    ("boxer_giant", "ground", "defense", "tank", 0, 18),
    ("beta_minion", "air", "any", "air_dps", 2, 3),
    ("bomber", "ground", "wall", "wall_breaker", 1, 12),
    ("baby_dragon", "air", "any", "air_dps", 2, 12),
    ("cannon_cart", "ground", "any", "ranged_dps", 2, 16),
    ("night_witch", "ground", "any", "ranged_dps", 2, 14),
    ("drop_ship", "air", "defense", "tank", 0, 15),
    ("power_pekka", "ground", "any", "tank", 0, 22),
    ("hog_glider", "air", "defense", "hybrid", 1, 12),
    ("electrofire_wizard", "ground", "any", "ranged_dps", 2, 14),
])
def test_troop_fields(name, movement, target, role, wave, housing):
    u = lookup_bb_unit(name)
    assert (u.movement, u.preferred_target, u.role, u.deploy_wave, u.housing_space) == (
        movement, target, role, wave, housing)


def test_catalog_heroes():
    assert [h.name for h in BB_HEROES] == ["battle_machine", "battle_copter"]
    bm, bc = BB_HEROES
    assert (bm.internal_name, bm.movement, bm.display_id) == ("BB Battle Machine", "ground", "Mesin Pertempuran")
    assert (bc.internal_name, bc.movement, bc.display_id) == ("BB Battle Copter", "air", "Helikopter Tempur")
    assert all(h.kind == "hero" and h.role == "hero" and h.has_active_ability and h.deploy_wave == 1
               for h in BB_HEROES)


def test_catalog_buildings_match_apk():
    assert len(BB_BUILDINGS) == 32
    assert {b.internal_name for b in BB_BUILDINGS} == APK_BUILDINGS
    assert len({b.name for b in BB_BUILDINGS}) == 32


@pytest.mark.parametrize("label,cat,g,a", [
    ("BB Crusher", "anti_ground", 3, 0),
    ("Crusher", "anti_ground", 3, 0),
    ("GiantCannon", "anti_ground", 3, 0),
    ("lava_launcher", "anti_ground", 3, 0),
    ("AirBombs", "anti_air", 0, 3),
    ("BB Firecrackers", "anti_air", 0, 2),
    ("Roaster", "dual_defense", 1, 2),
    ("MegaTesla", "dual_defense", 3, 3),
    ("x-bow", "dual_defense", 2, 2),
    ("BB OTTOs Outpost", "core", 0, 0),
    ("BuilderHall", "core", 0, 0),
    ("BB Gold Mine", "resource", 0, 0),
    ("BB Wall", "support", 0, 0),
])
def test_building_lookup_and_threat(label, cat, g, a):
    b = lookup_bb_building(label)
    assert b is not None and (b.category, b.threat_ground, b.threat_air) == (cat, g, a)


def test_defenses_have_threat_resources_do_not():
    for b in BB_BUILDINGS:
        if b.category in ("anti_ground", "anti_air", "dual_defense"):
            assert b.threat_ground + b.threat_air > 0, b
        if b.category in ("resource", "core"):
            assert (b.threat_ground, b.threat_air) == (0, 0), b
    assert lookup_bb_building("TownHallXYZ") is None and lookup_bb_building("") is None


@pytest.mark.parametrize("alias,name", [
    ("battle_machine", "battle_machine"), ("BB Battle Machine", "battle_machine"),
    ("Battle Machine", "battle_machine"), ("Mesin Pertempuran", "battle_machine"),
    ("Helikopter Tempur", "battle_copter"), ("BattleCopter", "battle_copter"),
    ("pekka", "power_pekka"), ("Power P.E.K.K.A", "power_pekka"), ("P.E.K.K.A Perkasa", "power_pekka"),
    ("BB Power PEKKA", "power_pekka"), ("Orang Barbar Murka", "raged_barbarian"),
    ("Pemanah Licik", "sneaky_archer"), ("Raksasa Petinju", "boxer_giant"), ("Minion Beta", "beta_minion"),
    ("Pengebom", "bomber"), ("Bayi Naga", "baby_dragon"), ("Gerobak Meriam", "cannon_cart"),
    ("Nenek Sihir Malam", "night_witch"), ("Kapal Drop", "drop_ship"), ("Babi Layang", "hog_glider"),
    ("Penyihir Elektro-Api", "electrofire_wizard"), ("Electrofire Wizard", "electrofire_wizard"),
    ("Hog Glider", "hog_glider"), ("  drop ship ", "drop_ship"),
])
def test_unit_lookup_aliases(alias, name):
    assert lookup_bb_unit(alias).name == name


def test_unit_lookup_unknown():
    for n in ("unknown_troop_1", "unknown_hero_1", "valkyrie", "", None):
        assert lookup_bb_unit(n) is None


def test_ability_and_wave_helpers():
    for name in APK_ACTIVE:
        assert has_active_ability(name)
    for name in APK_PASSIVE:
        assert not has_active_ability(name)
    assert has_active_ability("battle_copter") and has_active_ability("unknown_hero_1")
    assert not has_active_ability("unknown_troop_1")
    assert bb_deploy_wave("boxer_giant") == 0 and bb_deploy_wave("bomber") == 1
    assert bb_deploy_wave("battle_machine") == 1 and bb_deploy_wave("night_witch") == 2
    assert bb_deploy_wave("unknown_hero_2") == 1 and bb_deploy_wave("unknown_troop_3") == 0
    assert ability_delay_ms("bomber") == config.BB_TROOP_ABILITY_DEFAULT_DELAY_MS
    assert ability_delay_ms("cannon_cart") == lookup_bb_unit("cannon_cart").ability_delay_ms


def test_unit_info_validation():
    with pytest.raises(ValueError):
        BBUnitInfo("x", "BB X", "X", "X", "troop", "ground", "any", "tank", True, None, None, 0)
    with pytest.raises(ValueError):
        BBUnitInfo("x", "BB X", "X", "X", "troop", "ground", "any", "tank", False, None, None, 5)
    with pytest.raises(ValueError):
        BBBattleContext(stage=3)  # type: ignore[arg-type]


def test_is_air_army():
    assert is_air_army(bb_army([("beta_minion", "troop", 6), ("baby_dragon", "troop", 2),
                                ("battle_copter", "hero", 1), ("raged_barbarian", "troop", 2)]))
    assert not is_air_army(bb_army(STAGE1_ARMY))
    assert not is_air_army(bb_army([("unknown_troop_1", "troop", 9)]))


# ---------- Pemilihan sisi ----------

GROUND_ARMY = [("power_pekka", "troop", 2), ("cannon_cart", "troop", 3), ("battle_machine", "hero", 1)]
AIR_ARMY = [("beta_minion", "troop", 8), ("baby_dragon", "troop", 3), ("battle_copter", "hero", 1)]


def test_pick_side_prefers_weak_side():
    base = bb_base([det("Crusher", 880, 320)], weak_side=Side.TOP_LEFT)
    assert pick_bb_side(base, bb_army(GROUND_ARMY)) == Side.TOP_LEFT


def test_pick_side_ground_avoids_crusher():
    base = bb_base([det("Crusher", 880, 320), det("BB Air Bombs", 1500, 320), det("Firecrackers", 1500, 680)])
    army = bb_army(GROUND_ARMY)
    threats = bb_side_threats(base, army, usable_spawn_points(base, army))
    assert threats[Side.TOP_LEFT] == 3
    side = pick_bb_side(base, army)
    assert side != Side.TOP_LEFT and threats[side] == 0


def test_pick_side_ground_avoids_lava_and_giant_cannon():
    base = bb_base([det("Crusher", 880, 320), det("GiantCannon", 1500, 320),
                    det("LavaLauncher", 900, 680), det("Cannon", 1500, 680)])
    assert pick_bb_side(base, bb_army(GROUND_ARMY)) == Side.BOTTOM_RIGHT


def test_pick_side_air_avoids_air_bombs_and_firecrackers():
    base = bb_base([det("Crusher", 880, 320), det("BB Air Bombs", 1500, 320), det("Firecrackers", 1500, 680),
                    det("Roaster", 900, 680)])
    army = bb_army(AIR_ARMY)
    side = pick_bb_side(base, army)
    assert side not in (Side.TOP_RIGHT, Side.BOTTOM_RIGHT, Side.BOTTOM_LEFT)
    assert side == Side.TOP_LEFT  # Crusher tidak menembak udara


def test_pick_side_fallback_most_spawns():
    base = bb_base()
    base.spawn_points = [sp for sp in base.spawn_points if sp.side != Side.TOP_LEFT or sp.id < 2]
    base.spawn_points.append(SpawnPoint(99, (1750, 470), Side.TOP_RIGHT))
    assert pick_bb_side(base, bb_army(GROUND_ARMY)) == Side.TOP_RIGHT


def test_pick_side_no_spawns():
    base = bb_base()
    base.spawn_points = []
    assert pick_bb_side(base, bb_army(GROUND_ARMY)) is None
    plan = bb_rule_based_plan(base, bb_army(GROUND_ARMY))
    assert [a.type for a in plan.actions] == ["end"]


# ---------- Rule-based ----------

def test_rule_stage1_order_abilities_end():
    base, army = bb_base(), bb_army(STAGE1_ARMY)
    plan = bb_rule_based_plan(base, army)
    check_plan_invariants(plan, base, army)
    assert "stage 1" in plan.reasoning

    # tank (wave 0) -> bomber/hero (wave 1) -> dps (wave 2)
    tank_t = max(first_t(plan, "boxer_giant"), first_t(plan, "raged_barbarian"))
    assert first_t(plan, "boxer_giant") == 0
    assert tank_t < first_t(plan, "bomber") < first_t(plan, "battle_machine")
    assert first_t(plan, "battle_machine") < first_t(plan, "cannon_cart") < first_t(plan, "beta_minion")

    # semua slot di-deploy, count total = army
    for s in army:
        assert sum(a.count for a in plan.actions if a.type == "deploy" and a.unit == s.name) == s.count
    # troop disebar maks BB_SPREAD_MAX_POINTS titik
    assert len([a for a in plan.actions if a.type == "deploy" and a.unit == "beta_minion"]) == 4

    from builder_base.strategy import BB_CC_TOGGLES

    abil = [a for a in plan.actions if a.type == "hero_ability"]
    troop_abil = [a.unit for a in abil if a.unit != "battle_machine"]
    # bomber/boxer 1x, Cannon Cart toggle Mortar<->Wheels BB_CC_TOGGLES kali (genap, berakhir Wheels)
    assert sorted(troop_abil) == ["bomber", "boxer_giant"] + ["cannon_cart"] * BB_CC_TOGGLES
    assert not {"raged_barbarian", "beta_minion"} & set(troop_abil)
    for a in abil:
        last_deploy = max(d.t_ms for d in plan.actions if d.type == "deploy" and d.unit == a.unit)
        assert a.t_ms > last_deploy
    t_bomber = max(a.t_ms for a in plan.actions if a.type == "deploy" and a.unit == "bomber")
    last = max(d.t_ms for d in plan.actions if d.type == "deploy")
    assert first_t(plan, "bomber", "hero_ability") == max(t_bomber + config.BB_TROOP_ABILITY_DEFAULT_DELAY_MS,
                                                          last + 800)

    t_hero = first_t(plan, "battle_machine")
    hero_t = [a.t_ms for a in abil if a.unit == "battle_machine"]
    expected_hero = [
        t_hero + config.BB_HERO_FIRST_ABILITY_DELAY_MS + k * config.BB_HERO_ABILITY_RECHARGE_MS
        for k in range(config.BB_HERO_MAX_ABILITY_USES_PER_STAGE)
    ]
    assert hero_t == expected_hero
    assert plan.actions[-1].t_ms == plan.actions[-2].t_ms == max(a.t_ms for a in abil)


def test_rule_fast_deploy_single_hero_ability():
    base, army = bb_base(), bb_army(STAGE1_ARMY)
    slow = bb_rule_based_plan(base, army)
    plan = bb_rule_based_plan(base, army, BBBattleContext(fast_deploy=True))
    check_plan_invariants(plan, base, army)
    hero = [a for a in plan.actions if a.type == "hero_ability" and a.unit == "battle_machine"]
    assert len(hero) == 1 and hero[0].t_ms == first_t(plan, "battle_machine") + config.BB_HERO_FIRST_ABILITY_DELAY_MS
    assert first_t(plan, "cannon_cart") < first_t(slow, "cannon_cart")


def test_rule_stage2_survivors_and_reinforcement():
    base = bb_base([det("Crusher", 880, 320)])
    army = bb_army([("power_pekka", "troop", 1), ("raged_barbarian", "troop", 2), ("night_witch", "troop", 1),
                    ("battle_copter", "hero", 1), ("hog_glider", "troop", 0), ("electrofire_wizard", "troop", 2)])
    plan = bb_rule_based_plan(base, army, stage=2)
    check_plan_invariants(plan, base, army)
    assert "stage 2" in plan.reasoning
    assert "TOP_LEFT" not in plan.reasoning  # hindari Crusher (army ground)
    deployed = {a.unit for a in plan.actions if a.type == "deploy"}
    assert deployed == {"power_pekka", "raged_barbarian", "night_witch", "battle_copter", "electrofire_wizard"}
    assert first_t(plan, "power_pekka") == 0
    troop_abil = sorted(a.unit for a in plan.actions if a.type == "hero_ability" and a.unit != "battle_copter")
    assert troop_abil == ["electrofire_wizard", "night_witch", "power_pekka"]
    assert len([a for a in plan.actions if a.type == "hero_ability" and a.unit == "battle_copter"]) == (
        config.BB_HERO_MAX_ABILITY_USES_PER_STAGE
    )


def test_rule_unknown_deck():
    base, army = bb_base(), bb_army([("unknown_troop_1", "troop", 6), ("unknown_hero_1", "hero", 1),
                                     ("unknown_troop_2", "troop", 2), ("unknown_troop_3", "troop", 3)])
    plan = bb_rule_based_plan(base, army)
    check_plan_invariants(plan, base, army)
    # unknown_troop_* berada di wave 0 sehingga turun dulu sebelum unknown_hero_* (wave 1).
    assert first_t(plan, "unknown_troop_1") == 0
    assert max(first_t(plan, f"unknown_troop_{i}") for i in (1, 2, 3)) < first_t(plan, "unknown_hero_1")
    abil = [a for a in plan.actions if a.type == "hero_ability"]
    assert {a.unit for a in abil} == {"unknown_hero_1"} and len(abil) == config.BB_HERO_MAX_ABILITY_USES_PER_STAGE
    for s in army:
        assert sum(a.count for a in plan.actions if a.type == "deploy" and a.unit == s.name) == s.count


def test_rule_skips_spell_cc_and_not_ready():
    base = bb_base()
    army = bb_army([("boxer_giant", "troop", 1), ("rage", "spell", 2), ("clan_castle", "clan_castle", 1),
                    ("bomber", "troop", 2, False)])
    plan = bb_rule_based_plan(base, army)
    check_plan_invariants(plan, base, army)
    assert {a.unit for a in plan.actions if a.unit} == {"boxer_giant"}


def test_rule_hud_mask_and_hidden_bottom():
    base = bb_base(hidden_bottom=True, weak_side=Side.BOTTOM_LEFT)
    army = bb_army(STAGE1_ARMY)
    plan = bb_rule_based_plan(base, army)
    check_plan_invariants(plan, base, army)
    bar_top = min(s.slot_pos[1] for s in army)
    assert all(a.pos[1] < bar_top for a in plan.actions if a.type == "deploy")


def test_rule_scaled_screen():
    # layar lain (19.5:9): titik tetap valid HUD
    size = (2340, 1080)
    base = bb_base()
    base.screen_size = size
    profile = ScreenProfile(size)
    army = [ArmySlot(n, k, c, profile.to_screen((200 + i * 150, 1000), Corner.BOTTOM_LEFT))
            for i, (n, k, c) in enumerate(STAGE1_ARMY)]
    check_plan_invariants(bb_rule_based_plan(base, army), base, army)


# ---------- LLM ----------

class MockLLM:
    def __init__(self, *responses, delay=0.0):
        self.responses = list(responses)
        self.calls = []
        self.delay = delay

    def __call__(self, messages, timeout):
        self.calls.append((messages, timeout))
        if self.delay:
            time.sleep(self.delay)
        r = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        if isinstance(r, BaseException):
            raise r
        return r


def pj(actions, reasoning="tes"):
    return json.dumps({"reasoning": reasoning, "actions": actions})


GOOD_STAGE1 = pj([
    {"t_ms": 0, "type": "deploy", "unit": "boxer_giant", "side": "TR", "count": 2},
    {"t_ms": 0, "type": "deploy", "unit": "raged_barbarian", "side": "TR", "count": 4},
    {"t_ms": 800, "type": "deploy", "unit": "bomber", "side": "TR", "count": 2},
    {"t_ms": 1200, "type": "deploy", "unit": "battle_machine", "side": "TR"},
    {"t_ms": 2000, "type": "deploy", "unit": "cannon_cart", "side": "TR", "count": 2},
    {"t_ms": 2500, "type": "deploy", "unit": "beta_minion", "side": "TR", "count": 6},
    {"t_ms": 3500, "type": "hero_ability", "unit": "boxer_giant"},
    {"t_ms": 5200, "type": "hero_ability", "unit": "battle_machine"},
    {"t_ms": 20200, "type": "hero_ability", "unit": "battle_machine"},
])


def test_strategy_protocols():
    s = BBStrategy(llm=MockLLM(GOOD_STAGE1))
    assert isinstance(s, BBStrategyProtocol)
    _: Strategy = s  # kompatibel core.Strategy
    _p: BBStrategyProtocol = s


def test_llm_stage1_success():
    base, army = bb_base(), bb_army(STAGE1_ARMY)
    llm = MockLLM(GOOD_STAGE1)
    s = BBStrategy(llm=llm)
    plan = s.plan_attack(base, army)
    assert s.last_fallback_reason is None and s.last_repairs == []
    assert len(llm.calls) == 1
    check_plan_invariants(plan, base, army)
    assert plan.reasoning.startswith("BB stage 1")
    assert len([a for a in plan.actions if a.type == "hero_ability" and a.unit == "battle_machine"]) == (
        config.BB_HERO_MAX_ABILITY_USES_PER_STAGE
    )
    tr = {sp.pos for sp in base.spawn_points if sp.side == Side.TOP_RIGHT}
    assert any(a.pos in tr for a in plan.actions if a.type == "deploy")
    system = llm.calls[0][0][0]["content"]
    assert "BUILDER BASE" in system and "TIDAK ADA spell" in system
    payload = json.loads(llm.calls[0][0][1]["content"])
    assert payload["stage"] == 1
    assert sorted(payload["ability"]) == ["bomber", "boxer_giant", "cannon_cart"]


def test_llm_stage2_success():
    base = bb_base([det("Crusher", 880, 320)])
    army = bb_army([("power_pekka", "troop", 1), ("battle_copter", "hero", 1), ("sneaky_archer", "troop", 3)])
    llm = MockLLM(pj([
        {"t_ms": 0, "type": "deploy", "unit": "power_pekka", "side": "BR", "count": 1},
        {"t_ms": 500, "type": "deploy", "unit": "battle_copter", "side": "BR"},
        {"t_ms": 900, "type": "deploy", "unit": "sneaky_archer", "side": "BR", "count": 3},
        {"t_ms": 3000, "type": "hero_ability", "unit": "power_pekka"},
        {"t_ms": 4500, "type": "hero_ability", "unit": "battle_copter"},
    ]))
    s = BBStrategy(llm=llm)
    plan = s.plan_stage(base, army, stage=2)
    assert s.last_fallback_reason is None
    check_plan_invariants(plan, base, army)
    assert plan.reasoning.startswith("BB stage 2")
    assert json.loads(llm.calls[0][0][1]["content"])["stage"] == 2
    assert json.loads(llm.calls[0][0][1]["content"])["threat"]["TL"] == 3


def test_llm_repairs_spell_and_passive_ability():
    base, army = bb_base(), bb_army(STAGE1_ARMY + [("rage", "spell", 1)])
    llm = MockLLM(pj([
        {"t_ms": 0, "type": "deploy", "unit": "boxer_giant", "side": "TL", "count": 2},
        {"t_ms": 100, "type": "spell", "unit": "rage", "target": "CORE"},
        {"t_ms": 200, "type": "deploy", "unit": "raged_barbarian", "side": "TL", "count": 4},
        {"t_ms": 300, "type": "hero_ability", "unit": "battle_machine"},  # sebelum deploy
        {"t_ms": 400, "type": "deploy", "unit": "battle_machine", "side": "TL"},
        {"t_ms": 3000, "type": "hero_ability", "unit": "raged_barbarian"},  # troop pasif
        {"t_ms": 3100, "type": "deploy", "unit": "rage", "side": "TL"},  # kind spell
        {"t_ms": 3200, "type": "deploy", "unit": "bomber", "side": "TL", "count": 9},  # melebihi
        {"t_ms": 3300, "type": "deploy", "unit": "valkyrie", "side": "TL"},
        {"t_ms": 4400, "type": "hero_ability", "unit": "battle_machine"},
        {"t_ms": 4500, "type": "hero_ability", "unit": "boxer_giant"},
    ]))
    s = BBStrategy(llm=llm)
    plan = s.plan_attack(base, army)
    assert s.last_fallback_reason is None and len(llm.calls) == 1
    reasons = " | ".join(s.last_repairs)
    assert len(s.last_repairs) == 6
    assert "spell tidak ada di Builder Base" in reasons
    assert "sebelum unit itu di-deploy" in reasons
    assert "'raged_barbarian' tidak punya" in reasons
    assert "kind=spell" in reasons and "melebihi" in reasons and "'valkyrie' tidak ada" in reasons
    check_plan_invariants(plan, base, army)
    abil = [(a.unit, a.t_ms) for a in plan.actions if a.type == "hero_ability"]
    assert ("battle_machine", 4400) in abil and ("boxer_giant", 4500) in abil
    bm_t = [t for u, t in abil if u == "battle_machine"]
    assert len(bm_t) == config.BB_HERO_MAX_ABILITY_USES_PER_STAGE and bm_t[0] == 4400
    assert [t for u, t in abil if u == "boxer_giant"] == [4500]


def test_parse_hero_ability_capped_per_stage():
    base, army = bb_base(), bb_army([("battle_copter", "hero", 1)])
    spawns = usable_spawn_points(base, army)
    cap = config.BB_HERO_MAX_ABILITY_USES_PER_STAGE
    acts = [{"t_ms": 0, "type": "deploy", "unit": "battle_copter", "side": "TL"}]
    acts += [
        {"t_ms": 4000 + k * config.BB_HERO_ABILITY_RECHARGE_MS, "type": "hero_ability", "unit": "battle_copter"}
        for k in range(cap + 2)
        if 4000 + k * config.BB_HERO_ABILITY_RECHARGE_MS <= config.BB_MAX_T_MS
    ]
    parsed = parse_bb_plan(pj(acts), base, army, spawns)
    assert len([a for a in parsed.actions if a.type == "hero_ability"]) == cap
    assert len(parsed.dropped) == len(acts) - 1 - cap


def test_parse_hero_ability_recharge_spacing():
    base, army = bb_base(), bb_army([("battle_machine", "hero", 1)])
    spawns = usable_spawn_points(base, army)
    cap = config.BB_HERO_MAX_ABILITY_USES_PER_STAGE
    acts = [
        {"t_ms": 0, "type": "deploy", "unit": "battle_machine", "side": "TL"},
        {"t_ms": 4000, "type": "hero_ability", "unit": "battle_machine"},
        {"t_ms": 4100, "type": "hero_ability", "unit": "battle_machine"},  # terlalu cepat
        {"t_ms": 4200, "type": "hero_ability", "unit": "battle_machine"},  # terlalu cepat
        {"t_ms": 19000, "type": "hero_ability", "unit": "battle_machine"},  # tepat +15000ms -> lolos
        {"t_ms": 33999, "type": "hero_ability", "unit": "battle_machine"},  # 14999ms < 15000ms -> tolak
    ] + [
        {"t_ms": 4000 + k * config.BB_HERO_ABILITY_RECHARGE_MS, "type": "hero_ability", "unit": "battle_machine"}
        for k in range(2, cap + 1)
    ]
    parsed = parse_bb_plan(pj(acts), base, army, spawns)
    times = [a.t_ms for a in parsed.actions if a.type == "hero_ability"]
    assert times == [4000 + k * config.BB_HERO_ABILITY_RECHARGE_MS for k in range(cap)]
    assert len(parsed.dropped) == 4
    assert sum("recharge" in msg for msg in parsed.dropped) == 3
    assert sum(f"melebihi {cap}x" in msg for msg in parsed.dropped) == 1


def test_parse_rejects_t_ms_above_bb_max_t_ms():
    base, army = bb_base(), bb_army([("boxer_giant", "troop", 2), ("battle_machine", "hero", 1)])
    spawns = usable_spawn_points(base, army)
    acts = [
        {"t_ms": 0, "type": "deploy", "unit": "boxer_giant", "side": "TL", "count": 2},
        {"t_ms": config.BB_MAX_T_MS, "type": "deploy", "unit": "battle_machine", "side": "TL"},
        {"t_ms": config.BB_MAX_T_MS + 1, "type": "wait"},
        {"t_ms": 999_999, "type": "hero_ability", "unit": "battle_machine"},
    ]
    parsed = parse_bb_plan(pj(acts), base, army, spawns)
    assert all(a.t_ms <= config.BB_MAX_T_MS for a in parsed.actions)
    assert len(parsed.dropped) == 2
    assert all(str(config.BB_MAX_T_MS) in msg for msg in parsed.dropped)


def test_parse_same_t_ms_orders_deploy_before_hero_ability():
    base, army = bb_base(), bb_army([("battle_machine", "hero", 1)])
    spawns = usable_spawn_points(base, army)
    # LLM menaruh hero_ability di indeks 0 sebelum deploy di indeks 1 pada t_ms yang sama.
    acts = [
        {"t_ms": 1000, "type": "hero_ability", "unit": "battle_machine"},
        {"t_ms": 1000, "type": "deploy", "unit": "battle_machine", "side": "TL"},
    ]
    parsed = parse_bb_plan(pj(acts), base, army, spawns)
    types = [a.type for a in parsed.actions]
    assert types[0] == "deploy" and types[1] == "hero_ability" and types[-1] == "end"
    assert all(t == "hero_ability" for t in types[1:-1])
    assert parsed.actions[0].t_ms == parsed.actions[1].t_ms == 1000


def test_parse_strips_unclosed_think_tag():
    base, army = bb_base(), bb_army([("boxer_giant", "troop", 2)])
    spawns = usable_spawn_points(base, army)
    valid_json = pj([{"t_ms": 0, "type": "deploy", "unit": "boxer_giant", "side": "TL", "count": 2}])

    # <think> terpotong max_tokens berisi draft JSON -> harus ditolak sebagai jawaban kosong!
    truncated_thought = f"<think>draft awal: {valid_json} masih berpikir..."
    with pytest.raises(PlanError):
        parse_bb_plan(truncated_thought, base, army, spawns)

    # JSON valid yang diikuti trailing <think> tak tertutup -> tetap terparse.
    parsed = parse_bb_plan(f"{valid_json}\n<think>catatan terpotong", base, army, spawns)
    assert any(a.type == "deploy" and a.unit == "boxer_giant" for a in parsed.actions)

    # <think>...</think> tertutup diikuti JSON valid -> tetap terparse.
    parsed2 = parse_bb_plan(f"<think>rencana</think>\n{valid_json}", base, army, spawns)
    assert any(a.type == "deploy" and a.unit == "boxer_giant" for a in parsed2.actions)


def test_llm_retry_skips_empty_assistant_message():
    base, army = bb_base(), bb_army(STAGE1_ARMY)
    llm = MockLLM("   ", GOOD_STAGE1)
    s = BBStrategy(llm=llm)
    s.plan_attack(base, army)
    assert s.last_fallback_reason is None and len(llm.calls) == 2
    retry_msgs = llm.calls[1][0]
    assert all(m["role"] != "assistant" for m in retry_msgs)
    assert retry_msgs[-1]["role"] == "user" and "JSON tidak valid" in retry_msgs[-1]["content"]


def test_parse_errors():
    base, army = bb_base(), bb_army(STAGE1_ARMY)
    spawns = usable_spawn_points(base, army)
    with pytest.raises(PlanError):
        parse_bb_plan("bukan json", base, army, spawns)
    with pytest.raises(PlanError):
        parse_bb_plan(pj([{"t_ms": 0, "type": "spell", "unit": "rage", "target": "CORE"}]), base, army, spawns)
    with pytest.raises(PlanError):
        parse_bb_plan(json.dumps({"x": 1}), base, army, spawns)


def test_parse_caps_actions_and_ignores_end():
    base, army = bb_base(), bb_army([("raged_barbarian", "troop", 40)])
    spawns = usable_spawn_points(base, army)
    acts = [{"t_ms": i * 100, "type": "deploy", "unit": "raged_barbarian", "side": "TL", "count": 1}
            for i in range(25)] + [{"t_ms": 9999, "type": "end"}]
    parsed = parse_bb_plan(pj(acts), base, army, spawns)
    assert len([a for a in parsed.actions if a.type == "deploy"]) == config.BB_LLM_MAX_ACTIONS
    assert [a.type for a in parsed.actions].count("end") == 1


def test_llm_broken_json_falls_back():
    base, army = bb_base(), bb_army(STAGE1_ARMY)
    llm = MockLLM("```json {rusak", "masih rusak")
    s = BBStrategy(llm=llm)
    plan = s.plan_attack(base, army)
    assert len(llm.calls) == 2
    assert "JSON tetap invalid" in s.last_fallback_reason
    assert "fallback rule-based" in plan.reasoning
    check_plan_invariants(plan, base, army)


def test_llm_retry_then_success():
    base, army = bb_base(), bb_army(STAGE1_ARMY)
    llm = MockLLM("rusak", GOOD_STAGE1)
    s = BBStrategy(llm=llm)
    s.plan_attack(base, army)
    assert s.last_fallback_reason is None and len(llm.calls) == 2
    assert "JSON tidak valid" in llm.calls[1][0][-1]["content"]


def test_llm_timeout_falls_back():
    base, army = bb_base(), bb_army(STAGE1_ARMY)
    s = BBStrategy(llm=MockLLM(GOOD_STAGE1, delay=1.5), total_timeout_s=1.1)
    t0 = time.monotonic()
    plan = s.plan_stage(base, army, stage=2)
    assert time.monotonic() - t0 < 1.45
    assert "timeout" in s.last_fallback_reason
    assert plan.reasoning.startswith("BB stage 2 fallback rule-based")
    check_plan_invariants(plan, base, army)


def test_llm_exception_and_factory_failure_fall_back():
    base, army = bb_base(), bb_army(STAGE1_ARMY)
    s = BBStrategy(llm=MockLLM(RuntimeError("koneksi putus")))
    s.plan_attack(base, army)
    assert "request LLM gagal" in s.last_fallback_reason

    def bad_factory(timeout):
        raise RuntimeError("env kosong")
    s2 = BBStrategy(llm_factory=bad_factory)
    plan = s2.plan_attack(base, army)
    assert "client LLM tidak bisa dibuat" in s2.last_fallback_reason
    check_plan_invariants(plan, base, army)


def test_use_llm_false_offline():
    base, army = bb_base(), bb_army(STAGE1_ARMY)
    llm = MockLLM(GOOD_STAGE1)
    s = BBStrategy(llm=llm, use_llm=False, context=BBBattleContext(fast_deploy=True))
    plan = s.plan_attack(base, army)
    assert llm.calls == [] and "use_llm" in s.last_fallback_reason
    assert len([a for a in plan.actions if a.type == "hero_ability" and a.unit == "battle_machine"]) == 1


def test_build_messages_payload():
    base = bb_base([det("Crusher", 880, 320), det("AirBombs", 1500, 320)], hidden_bottom=True)
    army = bb_army(AIR_ARMY)
    msgs = build_bb_messages(base, army, usable_spawn_points(base, army), BBBattleContext(stage=2, bh_level=9))
    payload = json.loads(msgs[1]["content"])
    assert payload["stage"] == 2 and payload["bh"] == 9 and payload["air"] == 1
    assert payload["ability"] == ["baby_dragon"]
    assert payload["threat"]["TR"] == 3 and payload["threat"]["TL"] == 0
    assert all(k[1] != "spell" for k in payload["army"])
