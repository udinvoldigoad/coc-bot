"""T14: freeze ke defense; rage/haste/heal/clone ke jalur pasukan (PATH)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from core.contracts import ArmySlot
from core.fakes import sample_army, sample_base
from strategy import LLMStrategy, config, rule_based_plan
from strategy.geometry import core_target, usable_spawn_points
from strategy.hud import hud_hit, hud_rects
from strategy.parse import parse_plan
from strategy.prompt import build_messages


@pytest.fixture(autouse=True)
def hermetic_env(monkeypatch):
    monkeypatch.setattr(config, "ENV_FILES", ())
    for k in (config.ENV_BASE_URL, config.ENV_API_KEY, config.ENV_MODEL, config.ENV_TIMEOUT,
              config.ENV_REASONING_EFFORT):
        monkeypatch.delenv(k, raising=False)


def plan_json(actions, reasoning="tes"):
    return json.dumps({"reasoning": reasoning, "actions": actions})


def _system(base, army):
    return build_messages(base, army, usable_spawn_points(base, army))[0]["content"]


def _spell_line(system):
    return next(l for l in system.splitlines() if l.startswith("- spell: target"))


# ---------- Konfigurasi ----------

def test_config_mapping():
    assert config.PATH_TARGET_SPELLS == frozenset({"rage", "haste", "heal", "clone"})
    assert "freeze" not in config.PATH_TARGET_SPELLS
    assert "freeze" in config.DEFENSE_TARGET_SPELLS
    assert config.RULE_PATH_SPELL_INDEX == {"rage": 2, "haste": 1, "heal": 2, "clone": 2}
    for n in config.RULE_PATH_SPELL_INDEX.values():
        assert 1 <= n < config.PATH_SEGMENTS


# ---------- Fixture asli base_001 ----------

@pytest.fixture(scope="module")
def base_001():
    cv2 = pytest.importorskip("cv2")
    from vision import Vision

    path = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "bases" / "base_001.png"
    img = cv2.imread(str(path))
    assert img is not None, path
    v = Vision()
    base, army = v.analyze_base(img), v.detect_army(img)
    names = {s.name for s in army if s.ready and s.kind == "spell"}
    assert {"clone", "haste"} <= names, names
    assert base.defenses, "base_001 harus punya defense"
    return base, army


def _with_freeze(army):
    """Army base_001 + slot freeze (bar army fixture tidak memuat freeze; slot_pos diambil
    dari slot spell terakhir, tidak pernah ditap di test)."""
    last = [s for s in army if s.kind == "spell"][-1]
    return [*army, ArmySlot("freeze", "spell", 1, last.slot_pos)]


def _assert_outside_hud(plan, base):
    rects = hud_rects(base.screen_size)
    for a in plan.actions:
        if a.pos is not None:
            assert hud_hit(a.pos, rects) is None, a


def _spells(plan):
    return {a.unit: a for a in plan.actions if a.type == "spell"}


def test_base_001_rule_based_clone_haste_to_path(base_001):
    base, army = base_001
    plan = rule_based_plan(base, army)
    sp = _spells(plan)
    assert sp["clone"].note == "clone ke PATH2"
    assert sp["haste"].note == "haste ke PATH1"
    notes = [a.note for a in plan.actions if a.type == "spell"]
    assert "clone ke AD" not in notes and "haste ke AD" not in notes
    _assert_outside_hud(plan, base)


def test_base_001_rule_based_freeze_to_defense(base_001):
    base, army = base_001
    plan = rule_based_plan(base, _with_freeze(army))
    sp = _spells(plan)
    assert "PATH" not in sp["freeze"].note
    assert sp["freeze"].note != "freeze ke core"
    assert sp["clone"].note == "clone ke PATH2" and sp["haste"].note == "haste ke PATH1"
    _assert_outside_hud(plan, base)


def test_base_001_prompt_offers_path_to_clone_haste_not_freeze(base_001):
    base, army = base_001
    army = _with_freeze(army)
    system = _system(base, army)
    line = _spell_line(system)
    assert "PATH hanya clone/haste" in line
    assert "freeze" not in line
    assert "freeze ke defense" in system


def test_base_001_llm_clone_haste_path_freeze_defense(base_001):
    base, army = base_001
    army = _with_freeze(army)
    troop = next(s for s in army if s.ready and s.kind == "troop")
    side = usable_spawn_points(base, army)[0].side
    text = plan_json([
        {"t_ms": 0, "type": "deploy", "unit": troop.name, "side": side.value, "count": troop.count},
        {"t_ms": 2000, "type": "spell", "unit": "haste", "target": "PATH1", "count": 1},
        {"t_ms": 2500, "type": "spell", "unit": "clone", "target": "PATH2", "count": 2},
        {"t_ms": 3000, "type": "spell", "unit": "freeze", "target": "D0", "count": 1},
    ])
    strat = LLMStrategy(llm=lambda m, t: text)
    plan = strat.plan_attack(base, army)
    assert strat.last_fallback_reason is None
    assert strat.last_repairs == []
    sp = _spells(plan)
    assert sp["haste"].note == "haste ke PATH1"
    assert sp["clone"].note == "clone ke PATH2"
    assert "PATH" not in sp["freeze"].note
    _assert_outside_hud(plan, base)


def test_base_001_llm_freeze_to_path_dropped(base_001):
    base, army = base_001
    army = _with_freeze(army)
    troop = next(s for s in army if s.ready and s.kind == "troop")
    side = usable_spawn_points(base, army)[0].side
    text = plan_json([
        {"t_ms": 0, "type": "deploy", "unit": troop.name, "side": side.value, "count": troop.count},
        {"t_ms": 2000, "type": "spell", "unit": "freeze", "target": "PATH1", "count": 1},
        {"t_ms": 2500, "type": "spell", "unit": "clone", "target": "PATH2", "count": 2},
    ])
    strat = LLMStrategy(llm=lambda m, t: text)
    plan = strat.plan_attack(base, army)
    assert strat.last_fallback_reason is None
    assert any("freeze" in r and "PATH" in r for r in strat.last_repairs), strat.last_repairs
    sp = _spells(plan)
    assert "freeze" not in sp
    assert sp["clone"].note == "clone ke PATH2"
    _assert_outside_hud(plan, base)


# ---------- parse/repair dengan sample_base ----------

def _sample():
    base = sample_base()
    army = [*sample_army(), ArmySlot("haste", "spell", 1, (1500, 1000)),
            ArmySlot("clone", "spell", 2, (1600, 1000)), ArmySlot("freeze", "spell", 1, (1700, 1000))]
    return base, army


@pytest.mark.parametrize("unit,n", [("haste", 1), ("clone", 2), ("heal", 1), ("rage", 2)])
def test_parse_path_spells_accepted(unit, n):
    base, army = _sample()
    if not any(s.name == unit for s in army):
        army.append(ArmySlot(unit, "spell", 1, (1800, 1000)))
    spawns = usable_spawn_points(base, army)
    troop = next(s for s in army if s.kind == "troop")
    text = plan_json([
        {"t_ms": 0, "type": "deploy", "unit": troop.name, "side": spawns[0].side.value, "count": troop.count},
        {"t_ms": 2000, "type": "spell", "unit": unit, "target": f"PATH{n}", "count": 1},
    ])
    parsed = parse_plan(text, base, army, spawns)
    assert parsed.dropped == ()
    spell = next(a for a in parsed.actions if a.type == "spell")
    assert spell.unit == unit and spell.note == f"{unit} ke PATH{n}"


def test_parse_freeze_path_dropped_freeze_defense_kept():
    base, army = _sample()
    spawns = usable_spawn_points(base, army)
    troop = next(s for s in army if s.kind == "troop")
    text = plan_json([
        {"t_ms": 0, "type": "deploy", "unit": troop.name, "side": spawns[0].side.value, "count": troop.count},
        {"t_ms": 2000, "type": "spell", "unit": "freeze", "target": "PATH1", "count": 1},
        {"t_ms": 2500, "type": "spell", "unit": "freeze", "target": "D0", "count": 1},
    ])
    parsed = parse_plan(text, base, army, spawns)
    assert len(parsed.dropped) == 1 and "PATH" in parsed.dropped[0] and "freeze" in parsed.dropped[0]
    freezes = [a for a in parsed.actions if a.type == "spell" and a.unit == "freeze"]
    assert len(freezes) == 1
    assert freezes[0].note.startswith("freeze ke ") and "PATH" not in freezes[0].note


def test_rule_based_haste_path_point_sample():
    base, army = _sample()
    plan = rule_based_plan(base, army)
    sp = _spells(plan)
    assert sp["haste"].note == "haste ke PATH1"
    assert sp["clone"].note == "clone ke PATH2"
    assert "PATH" not in sp["freeze"].note
    assert core_target(base) is not None
    _assert_outside_hud(plan, base)


def test_prompt_no_freeze_tip_without_defenses():
    base, army = _sample()
    base = dataclasses.replace(base, defenses=[])
    system = _system(base, army)
    assert "freeze ke defense" not in system
    assert "freeze" not in _spell_line(system)
