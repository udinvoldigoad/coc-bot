"""Prompt hanya menawarkan target yang ada + repair action invalid (bukan retry)."""

from __future__ import annotations

import dataclasses
import json
import logging

import pytest

from core.contracts import ArmySlot, Side
from core.fakes import sample_army, sample_base
from strategy import LLMStrategy, config
from strategy.geometry import SIDE_ABBR
from strategy.parse import parse_plan
from strategy.prompt import build_messages
from strategy.tests.test_strategy import GOOD, MockLLM, plan_json


@pytest.fixture(autouse=True)
def no_hud_mask(request, monkeypatch):
    """Koordinat sintetis di file ini sengaja tidak memperhitungkan HUD; mask diuji di
    test_hud.py. Test fixture asli (test_real_*) tetap memakai mask."""
    if not request.node.name.startswith("test_real"):
        monkeypatch.setattr(config, "HUD_MASK_REF", ())


@pytest.fixture(autouse=True)
def hermetic_env(monkeypatch):
    monkeypatch.setattr(config, "ENV_FILES", ())
    for k in (config.ENV_BASE_URL, config.ENV_API_KEY, config.ENV_MODEL, config.ENV_TIMEOUT,
              config.ENV_REASONING_EFFORT):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def army():
    return sample_army()


def _system(base, army):
    return build_messages(base, army, base.spawn_points)[0]["content"]


def _spell_line(system: str) -> str:
    return next(line for line in system.splitlines() if "spell" in line and line.startswith("- "))


# ---------- prompt hanya target yang ada ----------

def test_no_town_hall_prompt_has_no_th(army):
    b = dataclasses.replace(sample_base(), town_hall=None)
    msgs = build_messages(b, army, b.spawn_points)
    assert "TH" not in msgs[0]["content"].replace("PATH", "")
    assert "th" not in json.loads(msgs[1]["content"])
    assert "CORE" in _spell_line(msgs[0]["content"])  # core_center masih ada


def test_town_hall_offered_when_detected(army):
    assert "TH|" in _spell_line(_system(sample_base(), army))


def test_defense_targets_only_detected(army):
    base = sample_base()
    n = len(base.defenses)
    line = _spell_line(_system(base, army))
    assert f"D0..D{n - 1}" in line
    none = dataclasses.replace(base, defenses=[])
    line = _spell_line(_system(none, army))
    assert "D0" not in line and "def dekat jalur" not in _system(none, army)


def test_no_spell_target_forbids_spell(army):
    b = dataclasses.replace(sample_base(), town_hall=None, core_center=None, defenses=[])
    system = _system(b, army)
    assert "JANGAN pakai spell" in system
    assert "PATH" not in system and "CORE" not in system and '"type":"spell"' not in system
    # konsisten dengan parse: spell tanpa target valid dibuang, deploy tetap dipakai
    text = plan_json([
        {"t_ms": 0, "type": "deploy", "unit": "wizard", "side": "BL", "count": 2},
        {"t_ms": 100, "type": "spell", "unit": "rage", "target": "CORE"},
    ])
    plan = parse_plan(text, b, army, b.spawn_points)
    assert len(plan.dropped) == 1 and "CORE" in plan.dropped[0]


def test_sides_only_with_spawns(army):
    base = sample_base()
    sides = {sp.side for sp in base.spawn_points}
    line = next(l for l in _system(base, army).splitlines() if '"side"' in l)
    for side, abbr in SIDE_ABBR.items():
        assert (abbr in line) == (side in sides), (abbr, line)


def test_no_spell_in_army_no_spell_rule():
    army = [ArmySlot("wizard", "troop", 10, (100, 1000))]
    system = _system(sample_base(), army)
    assert "jangan pakai type spell" in system
    assert "hero_ability\"" not in system  # contoh hero_ability hanya kalau ada hero


def test_path_only_for_spells_in_army(army):
    line = _spell_line(_system(sample_base(), army))
    in_army = sorted({s.name for s in army if s.ready and s.kind == "spell"} & config.PATH_TARGET_SPELLS)
    assert f"PATH hanya {'/'.join(in_army)}" in line


# ---------- repair, bukan retry ----------

MIXED = plan_json([
    {"t_ms": 0, "type": "deploy", "unit": "valkyrie", "side": "BL", "count": 6},
    {"t_ms": 100, "type": "deploy", "unit": "golem", "side": "BL", "count": 1},        # unit tidak ada
    {"t_ms": 200, "type": "deploy", "unit": "wizard", "side": "BR", "count": 2},       # sisi tanpa spawn
    {"t_ms": 2000, "type": "spell", "unit": "lightning", "target": "TH", "count": 1},  # TH tidak ada
    {"t_ms": 2500, "type": "spell", "unit": "rage", "target": "PATH1", "count": 1},
    {"t_ms": 3000, "type": "hero_ability", "unit": "barbarian_king"},                  # hero belum deploy
    {"t_ms": "x", "type": "wait"},                                                     # field salah
])


def _base_no_th_no_br():
    b = sample_base()
    spawns = [sp for sp in b.spawn_points if sp.side != Side.BOTTOM_RIGHT]
    return dataclasses.replace(b, town_hall=None, spawn_points=spawns)


def test_mixed_valid_invalid_used_without_retry(army, caplog):
    b = _base_no_th_no_br()
    system = build_messages(b, army, b.spawn_points)[0]["content"]
    assert "BR" not in system and "TH" not in system.replace("PATH", "")
    llm = MockLLM(MIXED, GOOD)
    strat = LLMStrategy(llm=llm)
    with caplog.at_level(logging.WARNING, logger="strategy.parse"):
        plan = strat.plan_attack(b, army)
    assert len(llm.calls) == 1
    assert strat.last_fallback_reason is None
    assert len(strat.last_repairs) == 5
    assert [r.split(":")[0] for r in strat.last_repairs] == [f"actions[{i}]" for i in (1, 2, 3, 5, 6)]
    assert any("golem" in r for r in strat.last_repairs)
    assert any("side BR" in r for r in strat.last_repairs)
    assert any("TH tidak ada" in r for r in strat.last_repairs)
    assert any("hero_ability" in r for r in strat.last_repairs)
    assert any("t_ms" in r for r in strat.last_repairs)
    units = {a.unit for a in plan.actions if a.type in ("deploy", "spell")}
    assert units == {"valkyrie", "rage"}
    warns = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert sum("repair: action dibuang" in m for m in warns) == 5


def test_repairs_reset_per_plan(army):
    strat = LLMStrategy(llm=MockLLM(MIXED, GOOD, GOOD))
    strat.plan_attack(_base_no_th_no_br(), army)
    assert strat.last_repairs
    strat._llm = MockLLM(GOOD)
    strat.plan_attack(sample_base(), army)
    assert strat.last_repairs == []


def test_broken_json_still_retries(army):
    llm = MockLLM("{rusak", GOOD)
    strat = LLMStrategy(llm=llm)
    strat.plan_attack(sample_base(), army)
    assert len(llm.calls) == 2
    assert strat.last_fallback_reason is None


def test_broken_json_twice_falls_back(army):
    llm = MockLLM("{rusak", "juga rusak")
    strat = LLMStrategy(llm=llm)
    plan = strat.plan_attack(sample_base(), army)
    assert len(llm.calls) == 2
    assert "fallback rule-based" in plan.reasoning


def test_no_valid_deploy_retries_with_reasons(army):
    no_deploy = plan_json([
        {"t_ms": 0, "type": "deploy", "unit": "golem", "side": "BL", "count": 1},
        {"t_ms": 100, "type": "spell", "unit": "rage", "target": "CORE"},
    ])
    llm = MockLLM(no_deploy, GOOD)
    strat = LLMStrategy(llm=llm)
    plan = strat.plan_attack(sample_base(), army)
    assert len(llm.calls) == 2
    retry = llm.calls[1][0][-1]["content"]
    assert "golem" in retry and "minimal satu deploy" in retry
    assert strat.last_fallback_reason is None and plan.reasoning == "tes"
