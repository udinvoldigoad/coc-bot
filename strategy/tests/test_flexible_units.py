"""T30: dukungan unit fleksibel (unknown_*, unit luar katalog) + fokus sisa 1 lightning ke AD."""

from __future__ import annotations

import dataclasses
import json

import pytest

from core.contracts import ArmySlot, BBox, BattlePlan, Corner, Detection, ScreenProfile
from core.fakes import sample_base
from strategy import LLMStrategy, config, notes, rule_based_plan
from strategy.catalog import SPELLS, lookup_unit
from strategy.geometry import usable_spawn_points
from strategy.hud import hud_hit, hud_rects
from strategy.parse import parse_plan
from strategy.prompt import build_messages, build_payload, build_system_prompt

DECK_9_YETI = [
    ("dragon", "troop", 9),
    ("pekka", "troop", 2),
    ("wall_breaker", "troop", 5),
    ("yeti", "troop", 30),
    ("barbarian_king", "hero", 1),
    ("archer_queen", "hero", 1),
    ("clone", "spell", 2),
    ("haste", "spell", 1),
    ("lightning", "spell", 4),
]

DECK_LIVE_2 = [
    ("dragon", "troop", 9),
    ("pekka", "troop", 2),
    ("wall_breaker", "troop", 5),
    ("yeti", "troop", 30),
    ("unknown_cc_1", "clan_castle", 1),
    ("barbarian_king", "hero", 1),
    ("archer_queen", "hero", 1),
    ("clone", "spell", 2),
    ("haste", "spell", 1),
    ("lightning", "spell", 4),
    ("unknown_spell_1", "spell", 1),
]

DECK_GENERIC = [
    ("unknown_troop_1", "troop", 20),
    ("unknown_hero_1", "hero", 1),
    ("unknown_cc_1", "clan_castle", 1),
    ("unknown_spell_1", "spell", 2),
]


@pytest.fixture(autouse=True)
def hermetic_env(monkeypatch):
    monkeypatch.setattr(config, "ENV_FILES", ())
    monkeypatch.setattr(notes, "_unverified_logged", False)
    for k in (config.ENV_BASE_URL, config.ENV_API_KEY, config.ENV_MODEL, config.ENV_TIMEOUT,
              config.ENV_REASONING_EFFORT):
        monkeypatch.delenv(k, raising=False)


def _army(entries, screen_size=(2400, 1080)) -> list[ArmySlot]:
    profile = ScreenProfile(screen_size)
    return [
        ArmySlot(name, kind, count, profile.to_screen((160 + i * 130, 1000), Corner.BOTTOM_LEFT))  # type: ignore[arg-type]
        for i, (name, kind, count) in enumerate(entries)
    ]


def _assert_outside_hud(actions, base) -> None:
    rects = hud_rects(base.screen_size)
    for a in actions:
        if a.pos is not None:
            assert hud_hit(a.pos, rects) is None, a


def _base_with_two_ads(th_label: str = "TownHall10"):
    b = sample_base()
    ad1 = Detection("AirDefense", BBox(865, 295, 70, 70), 0.92)   # center (900, 330)
    ad2 = Detection("AirDefense", BBox(1465, 665, 70, 70), 0.90)  # center (1500, 700)
    wt = Detection("WizardTower", BBox(1270, 570, 60, 60), 0.85)
    th = dataclasses.replace(b.town_hall, label=th_label)
    return dataclasses.replace(b, defenses=[wt, ad2, ad1], town_hall=th)


# ---------- Deck 11 slot (live_2) ----------

def test_live_2_prompt_compact_and_safe():
    base = sample_base()
    army_9 = _army(DECK_9_YETI)
    army_11 = _army(DECK_LIVE_2)
    spawns_9 = usable_spawn_points(base, army_9)
    spawns_11 = usable_spawn_points(base, army_11)

    sys_9 = build_system_prompt(base, army_9, spawns_9)
    sys_11 = build_system_prompt(base, army_11, spawns_11)
    payload_11 = build_payload(base, army_11, spawns_11)
    msgs_11 = build_messages(base, army_11, spawns_11)

    # Overhead system prompt untuk 2 slot ekstra <= +50 karakter
    assert len(sys_11) - len(sys_9) <= 50, (len(sys_9), len(sys_11))
    assert payload_11["tank"] == ["pekka", "yeti"]
    assert all(not u.startswith("unknown_") for u in payload_11["tank"])
    assert ["unknown_cc_1", "clan_castle", 1] in payload_11["army"]
    assert ["unknown_spell_1", "spell", 1] in payload_11["army"]

    spell_line = next(l for l in sys_11.splitlines() if l.startswith("- spell: target"))
    assert "PATH1..PATH2" in spell_line
    assert "clone/haste/unknown_spell_1" in spell_line
    assert len(msgs_11) == 2
    assert "Pakai SEMUA isi army: total count per unit = army" in sys_11
    assert f"Maks {config.LLM_MAX_ACTIONS} action" in sys_11 and config.LLM_MAX_ACTIONS >= 13


def test_live_2_rule_based_all_units_deployed_no_hud():
    base = _base_with_two_ads("TownHall10")
    army = _army(DECK_LIVE_2)
    plan = rule_based_plan(base, army)
    BattlePlan(plan.actions)
    _assert_outside_hud(plan.actions, base)

    # Semua 11 unit ter-deploy / ter-cast sesuai jumlah slot
    for name, kind, count in DECK_LIVE_2:
        typ = "spell" if kind == "spell" else "deploy"
        acts = [a for a in plan.actions if a.type == typ and a.unit == name]
        assert sum(a.count for a in acts) == count, (name, acts)

    # unknown_cc_1: 1 titik sesudah semua troop, sebelum hero
    troop_names = {n for n, k, _ in DECK_LIVE_2 if k == "troop"}
    last_troop_t = max(a.t_ms for a in plan.actions if a.type == "deploy" and a.unit in troop_names)
    (cc_act,) = [a for a in plan.actions if a.type == "deploy" and a.unit == "unknown_cc_1"]
    hero_acts = [a for a in plan.actions if a.type == "deploy" and a.unit in ("barbarian_king", "archer_queen")]
    assert last_troop_t < cc_act.t_ms < min(a.t_ms for a in hero_acts)

    # Hero abilities terjadwal untuk kedua hero
    abilities = {a.unit for a in plan.actions if a.type == "hero_ability"}
    assert abilities == {"barbarian_king", "archer_queen"}

    # unknown_spell_1 diarahkan ke PATH1
    (unk_sp,) = [a for a in plan.actions if a.type == "spell" and a.unit == "unknown_spell_1"]
    assert unk_sp.note == f"unknown_spell_1 ke PATH{config.RULE_CATALOG_PATH_INDEX}"

    # 4 lightning vs AD butuh 3 -> tepat 1 action tunggal count=4 di AD terdekat (BL -> AD1 (900,330))
    zaps = [a for a in plan.actions if a.type == "spell" and a.unit == "lightning"]
    assert len(zaps) == 1
    assert zaps[0].count == 4 and zaps[0].pos == (900, 330)
    assert zaps[0].note == "lightning ke AD (+1 cadangan)"


def test_live_2_parse_and_llm_zero_repairs_no_hud():
    base = _base_with_two_ads("TownHall10")
    army = _army(DECK_LIVE_2)
    side = base.weak_side.value  # BL -> terdekat ke AD (900, 330)
    # live_3c: 11 slot (termasuk unknown_cc_1 + unknown_spell_1) + 2 hero_ability = 13 action
    raw_actions = [
        {"t_ms": 0, "type": "deploy", "unit": "yeti", "side": side, "count": 30},
        {"t_ms": 600, "type": "deploy", "unit": "pekka", "side": side, "count": 2},
        {"t_ms": 1000, "type": "deploy", "unit": "dragon", "side": side, "count": 9},
        {"t_ms": 1600, "type": "deploy", "unit": "wall_breaker", "side": side, "count": 5},
        {"t_ms": 2200, "type": "deploy", "unit": "unknown_cc_1", "side": side, "count": 1},
        {"t_ms": 3000, "type": "deploy", "unit": "barbarian_king", "side": side, "count": 1},
        {"t_ms": 3400, "type": "deploy", "unit": "archer_queen", "side": side, "count": 1},
        {"t_ms": 4000, "type": "spell", "unit": "lightning", "target": "TH", "count": 4},
        {"t_ms": 4500, "type": "spell", "unit": "haste", "target": "PATH1", "count": 1},
        {"t_ms": 5000, "type": "spell", "unit": "clone", "target": "PATH2", "count": 2},
        {"t_ms": 5500, "type": "spell", "unit": "unknown_spell_1", "target": "PATH1", "count": 1},
        {"t_ms": 8000, "type": "hero_ability", "unit": "barbarian_king"},
        {"t_ms": 8500, "type": "hero_ability", "unit": "archer_queen"},
    ]
    assert len(raw_actions) == 13 <= config.LLM_MAX_ACTIONS  # 0 terpotong
    text = json.dumps({"reasoning": "Serang sisi lemah dengan tank dan spell jalur.", "actions": raw_actions})
    strat = LLMStrategy(llm=lambda m, t: text)
    plan = strat.plan_attack(base, army)

    assert strat.last_fallback_reason is None
    assert strat.last_repairs == []
    _assert_outside_hud(plan.actions, base)

    for name, kind, count in DECK_LIVE_2:
        typ = "spell" if kind == "spell" else "deploy"
        acts = [a for a in plan.actions if a.type == typ and a.unit == name]
        assert sum(a.count for a in acts) == count, name

    abilities = [a.unit for a in plan.actions if a.type == "hero_ability"]
    assert sorted(abilities) == ["archer_queen", "barbarian_king"]

    (unk_sp,) = [a for a in plan.actions if a.type == "spell" and a.unit == "unknown_spell_1"]
    assert unk_sp.note == "unknown_spell_1 ke PATH1"
    (zap,) = [a for a in plan.actions if a.type == "spell" and a.unit == "lightning"]
    assert zap.count == 4 and zap.pos == (900, 330) and zap.note == "lightning ke AD (+1 cadangan)"


# ---------- Deck serba generik (unknown_*) ----------

def test_generic_deck_rule_based():
    base = sample_base()
    army = _army(DECK_GENERIC)
    for name, _, _ in DECK_GENERIC:
        assert lookup_unit(name) is None

    plan = rule_based_plan(base, army)
    BattlePlan(plan.actions)
    _assert_outside_hud(plan.actions, base)

    troops = [a for a in plan.actions if a.type == "deploy" and a.unit == "unknown_troop_1"]
    assert 3 <= len(troops) <= config.SPREAD_MAX_POINTS
    assert sum(a.count for a in troops) == 20
    assert len({a.pos for a in troops}) == len(troops)

    (cc_act,) = [a for a in plan.actions if a.type == "deploy" and a.unit == "unknown_cc_1"]
    assert cc_act.count == 1
    assert cc_act.t_ms > max(a.t_ms for a in troops)

    (hero_act,) = [a for a in plan.actions if a.type == "deploy" and a.unit == "unknown_hero_1"]
    (ability_act,) = [a for a in plan.actions if a.type == "hero_ability" and a.unit == "unknown_hero_1"]
    assert hero_act.count == 1
    assert hero_act.t_ms >= cc_act.t_ms + config.RULE_STEP_MS + config.RULE_HERO_DELAY_MS
    assert ability_act.t_ms == hero_act.t_ms + config.RULE_ABILITY_DELAY_MS
    assert ability_act.t_ms >= config.RULE_HERO_DELAY_MS + config.RULE_ABILITY_DELAY_MS

    (spell_act,) = [a for a in plan.actions if a.type == "spell" and a.unit == "unknown_spell_1"]
    assert spell_act.count == 2
    assert spell_act.note == f"unknown_spell_1 ke PATH{config.RULE_CATALOG_PATH_INDEX}"


def test_generic_deck_prompt_and_parse():
    base = sample_base()
    army = _army(DECK_GENERIC)
    spawns = usable_spawn_points(base, army)

    msgs = build_messages(base, army, spawns)
    payload = json.loads(msgs[1]["content"])
    assert "tank" not in payload
    assert "troop utama dulu" in msgs[0]["content"]
    spell_line = next(l for l in msgs[0]["content"].splitlines() if l.startswith("- spell: target"))
    assert "PATH1..PATH2" in spell_line and "unknown_spell_1" in spell_line

    side = base.weak_side.value
    text = json.dumps({"reasoning": "Serang sisi lemah.", "actions": [
        {"t_ms": 0, "type": "deploy", "unit": "unknown_troop_1", "side": side, "count": 20},
        {"t_ms": 1000, "type": "deploy", "unit": "unknown_cc_1", "side": side, "count": 1},
        {"t_ms": 2000, "type": "deploy", "unit": "unknown_hero_1", "side": side, "count": 1},
        {"t_ms": 3000, "type": "spell", "unit": "unknown_spell_1", "target": "PATH1", "count": 1},
        {"t_ms": 3500, "type": "spell", "unit": "unknown_spell_1", "target": "TH", "count": 1},
        {"t_ms": 8000, "type": "hero_ability", "unit": "unknown_hero_1"},
    ]})
    parsed = parse_plan(text, base, army, spawns)
    assert parsed.dropped == ()
    _assert_outside_hud(parsed.actions, base)

    troops = [a for a in parsed.actions if a.type == "deploy" and a.unit == "unknown_troop_1"]
    assert 3 <= len(troops) <= config.SPREAD_MAX_POINTS and sum(a.count for a in troops) == 20
    assert len([a for a in parsed.actions if a.type == "deploy" and a.unit == "unknown_cc_1"]) == 1
    assert len([a for a in parsed.actions if a.type == "deploy" and a.unit == "unknown_hero_1"]) == 1
    assert len([a for a in parsed.actions if a.type == "hero_ability" and a.unit == "unknown_hero_1"]) == 1
    spell_notes = [a.note for a in parsed.actions if a.type == "spell" and a.unit == "unknown_spell_1"]
    assert spell_notes == ["unknown_spell_1 ke PATH1", "unknown_spell_1 ke TH"]


def test_out_of_catalog_named_units_and_accurate_path_error():
    base = sample_base()
    entries = [
        ("super_yeti", "troop", 10),
        ("sky_wagon", "siege", 1),
        ("goblin_king", "hero", 1),
        ("totem_spell_new", "spell", 1),
        ("freeze", "spell", 1),
    ]
    army = _army(entries)
    spawns = usable_spawn_points(base, army)

    plan = rule_based_plan(base, army)
    _assert_outside_hud(plan.actions, base)
    totem_rule = next(a for a in plan.actions if a.type == "spell" and a.unit == "totem_spell_new")
    assert totem_rule.note == f"totem_spell_new ke PATH{config.RULE_CATALOG_PATH_INDEX}"

    # totem_spell_new diterima di PATH2; freeze ditolak dengan daftar spell jalur yang akurat
    text = json.dumps({"actions": [
        {"t_ms": 0, "type": "deploy", "unit": "super_yeti", "side": "BL", "count": 10},
        {"t_ms": 500, "type": "deploy", "unit": "sky_wagon", "side": "BL", "count": 1},
        {"t_ms": 1500, "type": "deploy", "unit": "goblin_king", "side": "BL", "count": 1},
        {"t_ms": 2500, "type": "spell", "unit": "totem_spell_new", "target": "PATH2", "count": 1},
        {"t_ms": 3000, "type": "spell", "unit": "freeze", "target": "PATH1", "count": 1},
        {"t_ms": 7500, "type": "hero_ability", "unit": "goblin_king"},
    ]})
    parsed = parse_plan(text, base, army, spawns)
    assert len(parsed.dropped) == 1
    err = parsed.dropped[0]
    expected_path_spells = set(config.PATH_TARGET_SPELLS) | {u.name for u in SPELLS if u.spell_target == "path"}
    for sp_name in (*expected_path_spells, "totem_spell_new"):
        assert sp_name in err, (sp_name, err)
    assert "'freeze'" in err


# ---------- Fokus Lightning ke AD (total=4 vs total=5 vs flag False) ----------

def test_lightning_four_vs_three_needed_single_action_even_when_llm_splits(monkeypatch):
    base = _base_with_two_ads("TownHall10")
    army = _army([("dragon", "troop", 9), ("lightning", "spell", 4)])
    spawns = usable_spawn_points(base, army)

    # LLM mencoba memecah 3 ke D2 + 1 ke TH -> tetap digabung jadi 1 action count=4 di AD terdekat!
    text = json.dumps({"actions": [
        {"t_ms": 0, "type": "deploy", "unit": "dragon", "side": "TL", "count": 9},
        {"t_ms": 2500, "type": "spell", "unit": "lightning", "target": "D2", "count": 3},
        {"t_ms": 3000, "type": "spell", "unit": "lightning", "target": "TH", "count": 1},
    ]})
    parsed = parse_plan(text, base, army, spawns)
    assert parsed.dropped == ()
    zaps = [a for a in parsed.actions if a.type == "spell" and a.unit == "lightning"]
    assert len(zaps) == 1
    assert zaps[0].pos == (900, 330)
    assert zaps[0].count == 4
    assert zaps[0].note == "lightning ke AD (+1 cadangan)"
    assert config.LIGHTNING_AD_VERIFIED_LIVE is False

    # Bila LIGHTNING_SINGLE_SPARE_TO_AD=False -> kembali 3 ke AD + 1 sisa ke TH
    monkeypatch.setattr(config, "LIGHTNING_SINGLE_SPARE_TO_AD", False)
    parsed_off = parse_plan(text, base, army, spawns)
    zaps_off = [a for a in parsed_off.actions if a.type == "spell" and a.unit == "lightning"]
    assert [(a.pos, a.count, a.note) for a in zaps_off] == [
        ((900, 330), 3, "lightning ke AD"),
        (base.town_hall.bbox.center, 1, "lightning sisa ke TH: AD butuh 3, sisa 1"),
    ]


def test_lightning_five_vs_three_needed_still_splits_two_to_th():
    base = _base_with_two_ads("TownHall10")
    army = _army([("dragon", "troop", 9), ("lightning", "spell", 5)])
    spawns = usable_spawn_points(base, army)
    text = json.dumps({"actions": [
        {"t_ms": 0, "type": "deploy", "unit": "dragon", "side": "TL", "count": 9},
        {"t_ms": 2500, "type": "spell", "unit": "lightning", "target": "TH", "count": 5},
    ]})
    parsed = parse_plan(text, base, army, spawns)
    assert parsed.dropped == ()
    zaps = [a for a in parsed.actions if a.type == "spell" and a.unit == "lightning"]
    assert [(a.pos, a.count, a.note) for a in zaps] == [
        ((900, 330), 3, "lightning ke AD"),
        (base.town_hall.bbox.center, 2, "lightning sisa ke TH: AD butuh 3, sisa 2"),
    ]
