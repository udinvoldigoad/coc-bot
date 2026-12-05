"""T25: katalog unit Home Village + integrasi ke strategi (yeti, routing spell katalog)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.contracts import ArmySlot, BattlePlan, Corner, ScreenProfile, Side
from core.fakes import sample_base
from strategy import LLMStrategy, config, game_data, rule_based_plan
from strategy.catalog import (DARK_TROOPS, ELIXIR_TROOPS, EVENT_TROOPS, HERO_PETS, HEROES, SIEGE_MACHINES,
                              SPELLS, SUPER_TROOPS, UNITS, UnitInfo, deploy_wave, is_defense_spell,
                              is_path_spell, lookup_unit, normalize_name)
from strategy.geometry import usable_spawn_points
from strategy.hud import hud_hit, hud_rects
from strategy.parse import parse_plan
from strategy.prompt import build_messages

DECK_UNITS = ("dragon", "pekka", "wall_breaker", "barbarian_king", "archer_queen", "clone", "haste", "lightning")

# Deck sekarang (vision/test_runtime_regressions.py EXPECTED_ARMY) + yeti 30 = 9 slot.
_DECK = [("dragon", "troop", 9), ("pekka", "troop", 2), ("wall_breaker", "troop", 5),
         ("barbarian_king", "hero", 1), ("archer_queen", "hero", 1),
         ("clone", "spell", 2), ("haste", "spell", 1), ("lightning", "spell", 4)]
_DECK_YETI = _DECK[:3] + [("yeti", "troop", 30)] + _DECK[3:]


@pytest.fixture(autouse=True)
def hermetic_env(monkeypatch):
    monkeypatch.setattr(config, "ENV_FILES", ())
    for k in (config.ENV_BASE_URL, config.ENV_API_KEY, config.ENV_MODEL, config.ENV_TIMEOUT,
              config.ENV_REASONING_EFFORT):
        monkeypatch.delenv(k, raising=False)


def _army(entries, screen_size=(2400, 1080)):
    """Slot bar army dijangkar ke kiri bawah seperti core.fakes.sample_army (tidak pernah ditap)."""
    profile = ScreenProfile(screen_size)
    return [ArmySlot(n, k, c, profile.to_screen((200 + i * 150, 1000), Corner.BOTTOM_LEFT))  # type: ignore[arg-type]
            for i, (n, k, c) in enumerate(entries)]


def _deploys(actions, unit):
    return [a for a in actions if a.type == "deploy" and a.unit == unit]


def _assert_outside_hud(actions, base):
    rects = hud_rects(base.screen_size)
    for a in actions:
        if a.pos is not None:
            assert hud_hit(a.pos, rects) is None, a


def _assert_yeti_spread(actions, base, total=30):
    yetis = _deploys(actions, "yeti")
    assert 3 <= len(yetis) <= config.SPREAD_MAX_POINTS, yetis
    assert sum(a.count for a in yetis) == total and all(a.count >= 1 for a in yetis)
    assert len({a.pos for a in yetis}) == len(yetis)
    _assert_outside_hud(yetis, base)
    return yetis


# ---------- integritas katalog ----------

def test_no_duplicate_names_or_aliases():
    seen: dict[str, str] = {}
    for u in UNITS:
        for key in {normalize_name(n) for n in (u.name, *u.aliases)}:
            for k in {key, key.replace("_", "")}:
                assert seen.setdefault(k, u.name) == u.name, (k, seen[k], u.name)
    assert len({u.name for u in UNITS}) == len(UNITS)


def test_unit_info_frozen_and_fields():
    u = lookup_unit("yeti")
    with pytest.raises(Exception):
        u.housing_space = 1  # type: ignore[misc]
    for f in ("name", "kind", "role", "movement", "target_preference", "spell_target", "deployable",
              "housing_space", "aliases"):
        assert hasattr(u, f)


def test_vocabulary():
    kinds = {"troop", "spell", "hero", "siege", "pet", "clan_castle"}
    roles = {None, "tank", "tank_damage", "damage", "wall_breaker", "support"}
    moves = {None, "ground", "air"}
    targets = {None, "any", "defense", "resource", "wall", "air_defense", "town_hall"}
    for u in UNITS:
        assert u.name == normalize_name(u.name)
        assert u.kind in kinds and u.role in roles and u.movement in moves, u
        assert u.target_preference in targets, u
        assert (u.spell_target in {None, "defense", "path"}) if u.kind == "spell" else u.spell_target is None
        assert u.housing_space is None or u.housing_space > 0


def test_category_counts():
    assert all(u.category == "elixir" for u in ELIXIR_TROOPS)
    assert all(u.category == "dark_elixir" for u in DARK_TROOPS)
    assert all(u.category == "super" for u in SUPER_TROOPS)
    assert all(u.category == "event" for u in EVENT_TROOPS)
    assert {u.name for u in HEROES} == {"barbarian_king", "archer_queen", "grand_warden", "royal_champion",
                                        "minion_prince"}
    assert len(SPELLS) >= 14 and len(SIEGE_MACHINES) >= 7 and len(HERO_PETS) >= 10


@pytest.mark.parametrize("name", [*DECK_UNITS, "yeti"])
def test_deck_units_found(name):
    u = lookup_unit(name)
    assert u is not None and u.name == name and u.deployable


def test_yeti_attributes():
    y = lookup_unit("yeti")
    assert (y.kind, y.movement, y.role, y.category) == ("troop", "ground", "tank_damage", "elixir")
    assert y.housing_space == 18
    assert deploy_wave("yeti") == 0


@pytest.mark.parametrize("raw, name", [
    ("Yeti", "yeti"), (" YETI ", "yeti"), ("P.E.K.K.A", "pekka"), ("Wall Breaker", "wall_breaker"),
    ("wall-breaker", "wall_breaker"), ("WallBreaker", "wall_breaker"), ("Barbarian King", "barbarian_king"),
    ("BK", "barbarian_king"), ("Archer-Queen", "archer_queen"), ("Lightning Spell", "lightning"),
    ("healing", "heal"), ("Healing Spell", "heal"), ("Clone_Spell", "clone"), ("EQ", "earthquake"),
    ("L.A.S.S.I", "lassi"), ("Minion Prince", "minion_prince"), ("Wall Wrecker", "wall_wrecker"),
])
def test_lookup_tolerant(raw, name):
    assert lookup_unit(raw).name == name


@pytest.mark.parametrize("raw", ["", None, "tidak_ada", "townhall", "spell"])
def test_lookup_unknown_none(raw):
    assert lookup_unit(raw) is None


def test_all_pets_not_deployable():
    assert HERO_PETS and all(u.kind == "pet" and u.deployable is False for u in HERO_PETS)
    assert all(u.deployable for u in UNITS if u.kind != "pet")


def test_spells_consistent_with_config():
    for name in config.PATH_TARGET_SPELLS | set(config.RULE_PATH_SPELL_INDEX):
        assert lookup_unit(name).spell_target == "path", name
    for name in config.DEFENSE_TARGET_SPELLS | config.LIGHTNING_UNITS:
        assert lookup_unit(name).spell_target == "defense", name
    for name in ("earthquake", "overgrowth", "skeleton", "bat"):
        assert lookup_unit(name).spell_target == "defense" and is_defense_spell(name), name
    for name in ("invisibility", "jump", "recall", "poison"):
        assert lookup_unit(name).spell_target == "path" and is_path_spell(name), name
    for name in ("lightning", "freeze"):
        assert not is_path_spell(name) and is_defense_spell(name)
    for name in ("rage", "haste", "heal", "clone"):
        assert is_path_spell(name) and not is_defense_spell(name)
    assert all(u.kind == "spell" for u in SPELLS)


def test_game_data_api_intact_and_reexports():
    assert game_data.LIGHTNING_DAMAGE[8] == 480
    assert game_data.AIR_DEFENSE[9] == (1300, 11)
    assert game_data.zaps_per_air_defense(11, 8) == 3
    assert game_data.th_level_from_label("TownHall10") == 10
    assert game_data.lookup_unit is lookup_unit and game_data.UnitInfo is UnitInfo
    assert config.LIGHTNING_AD_VERIFIED_LIVE is False
    assert game_data.CATALOG_VERIFIED_LIVE is False and game_data.CATALOG_ACCESSED


# ---------- integrasi: deck 9 slot dengan yeti 30 ----------

def _deck_base():
    return sample_base()  # hidden_bottom=True, HUD mask aktif


def test_prompt_contains_yeti_tank_only_army_units():
    base, army = _deck_base(), _army(_DECK_YETI)
    msgs = build_messages(base, army, usable_spawn_points(base, army))
    payload = json.loads(msgs[1]["content"])
    assert ["yeti", "troop", 30] in payload["army"]
    assert payload["tank"] == ["pekka", "yeti"]
    assert "troop di tank dulu" in msgs[0]["content"]
    text = msgs[0]["content"] + msgs[1]["content"]
    for absent in ("golem", "lava_hound", "lassi", "grand_warden", "earthquake"):
        assert absent not in text  # bukan seluruh katalog


def test_prompt_size_not_bloated():
    base = _deck_base()

    def size(entries):
        a = _army(entries)
        m = build_messages(base, a, usable_spawn_points(base, a))
        return len(m[0]["content"]) + len(m[1]["content"])

    deck, deck_yeti = size(_DECK), size(_DECK_YETI)
    # Sebelum T25 (diukur): deck 1379, deck+yeti 1399 karakter. Info katalog <= +60.
    assert deck <= 1379 + 60 and deck_yeti <= 1399 + 60, (deck, deck_yeti)
    assert deck_yeti - deck < 60


def test_rule_based_yeti_spread_early_wave_outside_hud():
    base, army = _deck_base(), _army(_DECK_YETI)
    plan = rule_based_plan(base, army)
    yetis = _assert_yeti_spread(plan.actions, base)
    deploys = [a for a in plan.actions if a.type == "deploy"]
    first_yeti = min(a.t_ms for a in yetis)
    # gelombang awal: yeti (tank) sebelum troop non-tank (dragon, wall_breaker) dan hero
    for unit in ("dragon", "wall_breaker", "barbarian_king", "archer_queen"):
        assert first_yeti < min(a.t_ms for a in deploys if a.unit == unit), unit
    _assert_outside_hud(plan.actions, base)
    BattlePlan(plan.actions)


def test_rule_based_current_deck_tank_first_counts_kept():
    base, army = _deck_base(), _army(_DECK)
    plan = rule_based_plan(base, army)
    for unit, n in (("dragon", 9), ("pekka", 2), ("wall_breaker", 5)):
        assert sum(a.count for a in _deploys(plan.actions, unit)) == n
    assert min(a.t_ms for a in _deploys(plan.actions, "pekka")) < min(a.t_ms for a in _deploys(plan.actions, "dragon"))
    notes = {a.unit: a.note for a in plan.actions if a.type == "spell" and a.unit in ("clone", "haste")}
    assert notes == {"clone": "clone ke PATH2", "haste": "haste ke PATH1"}
    _assert_outside_hud(plan.actions, base)


def test_fake_llm_yeti_spread_outside_hud():
    base, army = _deck_base(), _army(_DECK_YETI)
    side = base.weak_side.value
    text = json.dumps({"reasoning": "yeti tank dulu", "actions": [
        {"t_ms": 0, "type": "deploy", "unit": "yeti", "side": side, "count": 30},
        {"t_ms": 1500, "type": "deploy", "unit": "pekka", "side": side, "count": 2},
        {"t_ms": 2500, "type": "deploy", "unit": "dragon", "side": side, "count": 9},
        {"t_ms": 3000, "type": "deploy", "unit": "wall_breaker", "side": side, "count": 5},
        {"t_ms": 4000, "type": "deploy", "unit": "barbarian_king", "side": side},
        {"t_ms": 4500, "type": "spell", "unit": "haste", "target": "PATH1", "count": 1},
        {"t_ms": 5000, "type": "spell", "unit": "clone", "target": "PATH2", "count": 2},
        {"t_ms": 5500, "type": "spell", "unit": "lightning", "target": "D0", "count": 4},
    ]})
    seen = []
    strat = LLMStrategy(llm=lambda m, t: seen.append(m) or text)
    plan = strat.plan_attack(base, army)
    assert strat.last_fallback_reason is None and strat.last_repairs == []
    assert "yeti" in seen[0][1]["content"]
    yetis = _assert_yeti_spread(plan.actions, base)
    assert all(a.note.startswith("yeti sisi BL") for a in yetis)
    _assert_outside_hud(plan.actions, base)


# ---------- routing spell katalog (rule-based + parser) ----------

@pytest.mark.parametrize("spell", ["jump", "invisibility", "recall", "poison"])
def test_catalog_path_spells_routed_to_path(spell):
    base = _deck_base()
    army = _army(_DECK + [(spell, "spell", 1)])
    plan = rule_based_plan(base, army)
    note = next(a.note for a in plan.actions if a.type == "spell" and a.unit == spell)
    assert note == f"{spell} ke PATH{config.RULE_CATALOG_PATH_INDEX}"
    spawns = usable_spawn_points(base, army)
    text = json.dumps({"actions": [
        {"t_ms": 0, "type": "deploy", "unit": "dragon", "side": base.weak_side.value, "count": 9},
        {"t_ms": 2000, "type": "spell", "unit": spell, "target": "PATH1", "count": 1}]})
    parsed = parse_plan(text, base, army, spawns)
    assert parsed.dropped == ()
    system = build_messages(base, army, spawns)[0]["content"]
    assert spell in next(l for l in system.splitlines() if l.startswith("- spell: target"))


@pytest.mark.parametrize("spell", ["earthquake", "overgrowth"])
def test_catalog_defense_spells_not_path(spell):
    base = _deck_base()
    army = _army(_DECK + [(spell, "spell", 1)])
    plan = rule_based_plan(base, army)
    note = next(a.note for a in plan.actions if a.type == "spell" and a.unit == spell)
    assert "PATH" not in note
    spawns = usable_spawn_points(base, army)
    text = json.dumps({"actions": [
        {"t_ms": 0, "type": "deploy", "unit": "dragon", "side": base.weak_side.value, "count": 9},
        {"t_ms": 2000, "type": "spell", "unit": spell, "target": "PATH1", "count": 1}]})
    parsed = parse_plan(text, base, army, spawns)
    assert len(parsed.dropped) == 1 and "PATH" in parsed.dropped[0]
    assert f"{spell} ke defense" in build_messages(base, army, spawns)[0]["content"]


def test_lightning_freeze_rage_rules_unchanged():
    base = _deck_base()
    army = _army([("dragon", "troop", 9), ("rage", "spell", 1), ("freeze", "spell", 1),
                  ("lightning", "spell", 3)])
    plan = rule_based_plan(base, army)
    sp = {a.unit: a.note for a in plan.actions if a.type == "spell"}
    assert sp["rage"] == f"rage ke PATH{config.RULE_PATH_SPELL_INDEX['rage']}"
    assert "PATH" not in sp["freeze"] and "PATH" not in sp["lightning"]
    assert sp["lightning"] == "lightning ke AD"


# ---------- fixture asli base_001 + slot yeti ----------

@pytest.fixture(scope="module")
def base_001_yeti():
    cv2 = pytest.importorskip("cv2")
    from vision import Vision

    path = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "bases" / "base_001.png"
    img = cv2.imread(str(path))
    assert img is not None, path
    v = Vision()
    base, army = v.analyze_base(img), v.detect_army(img)
    # Bar army fixture belum memuat yeti: tambah slot (slot_pos = slot troop terakhir, tidak ditap).
    last = [s for s in army if s.kind == "troop"][-1]
    return base, [*army, ArmySlot("yeti", "troop", 30, last.slot_pos)]


def test_real_base_001_yeti_rule_and_llm(base_001_yeti):
    base, army = base_001_yeti
    plan = rule_based_plan(base, army)
    _assert_yeti_spread(plan.actions, base)
    _assert_outside_hud(plan.actions, base)
    side = usable_spawn_points(base, army)[0].side
    text = json.dumps({"actions": [{"t_ms": 0, "type": "deploy", "unit": "yeti", "side": side.value, "count": 30}]})
    strat = LLMStrategy(llm=lambda m, t: text)
    plan = strat.plan_attack(base, army)
    assert strat.last_fallback_reason is None
    yetis = _assert_yeti_spread(plan.actions, base)
    assert {a.note.split()[2] for a in yetis} == {next(k for k, v in _ABBR.items() if v == side)}


_ABBR = {"TL": Side.TOP_LEFT, "TR": Side.TOP_RIGHT, "BL": Side.BOTTOM_LEFT, "BR": Side.BOTTOM_RIGHT}
