"""T46: perbaikan audit strategy (batas t_ms, spell vs AD hancur, poison PATH, <think>
terpotong, urutan hero_ability, retry tanpa assistant kosong, data APK 19.32.4)."""

from __future__ import annotations

import dataclasses
import json
import logging
import sys
import types

import pytest

from core.contracts import ArmySlot, BBox, Detection
from core.fakes import sample_army, sample_base
from strategy import LLMStrategy, config, notes, rule_based_plan
from strategy.catalog import is_defense_spell, is_path_spell, lookup_unit
from strategy.geometry import usable_spawn_points
from strategy.parse import PlanError, extract_json, parse_plan
from strategy.tests.test_strategy import GOOD, MockLLM


@pytest.fixture(autouse=True)
def hermetic(monkeypatch):
    monkeypatch.setattr(config, "ENV_FILES", ())
    monkeypatch.setattr(notes, "_unverified_logged", False)
    for k in (config.ENV_BASE_URL, config.ENV_API_KEY, config.ENV_MODEL, config.ENV_TIMEOUT,
              config.ENV_REASONING_EFFORT):
        monkeypatch.delenv(k, raising=False)


def _ad(x, y):
    return Detection("AirDefense", BBox(x - 35, y - 35, 70, 70), 0.9)


_WT = Detection("WizardTower", BBox(1270, 570, 60, 60), 0.8)


def _base(*defenses):
    return dataclasses.replace(sample_base(), defenses=list(defenses))


def _army(*extra):
    slots = sample_army()
    ref = slots[-1]
    return slots + [ArmySlot(n, k, c, ref.slot_pos, True) for n, k, c in extra]  # type: ignore[arg-type]


def _parse(base, army, actions):
    return parse_plan(json.dumps({"reasoning": "t", "actions": actions}), base, army,
                      usable_spawn_points(base, army))


def _deploy(t=0):
    return {"t_ms": t, "type": "deploy", "unit": "valkyrie", "side": "TL", "count": 12}


def _spell(unit, target, t=2500, count=1):
    return {"t_ms": t, "type": "spell", "unit": unit, "target": target, "count": count}


def _spells(actions, unit):
    return [a for a in actions if a.type == "spell" and a.unit == unit]


# ---------- 1. batas atas t_ms ----------

def test_max_t_ms_below_battle_timer():
    assert config.MAX_T_MS == 170_000 < 180_000


def test_t_ms_above_max_dropped():
    b, army = sample_base(), sample_army()
    parsed = _parse(b, army, [_deploy(), _spell("rage", "PATH1", t=1_000_000_000),
                              _spell("rage", "PATH2", t=config.MAX_T_MS)])
    assert len(parsed.dropped) == 1 and "actions[1]" in parsed.dropped[0] and "melebihi" in parsed.dropped[0]
    assert max(a.t_ms for a in parsed.actions) == config.MAX_T_MS
    assert [a.t_ms for a in _spells(parsed.actions, "rage")] == [config.MAX_T_MS]


# ---------- 2. poison ke PATH ----------

def test_poison_is_path_spell():
    u = lookup_unit("poison")
    assert u.spell_target == "path" and is_path_spell("poison") and not is_defense_spell("poison")


def test_poison_rule_based_and_llm_path():
    b = sample_base()
    army = _army(("poison", "spell", 1))
    plan = rule_based_plan(b, army)
    (p,) = _spells(plan.actions, "poison")
    assert p.note == f"poison ke PATH{config.RULE_CATALOG_PATH_INDEX}"
    parsed = _parse(b, army, [_deploy(), _spell("poison", "PATH1")])
    assert parsed.dropped == () and _spells(parsed.actions, "poison")[0].note == "poison ke PATH1"


# ---------- 2. spell non-lightning tidak menumpuk di AD hancur ----------

@pytest.fixture
def no_hud(monkeypatch):
    monkeypatch.setattr(config, "HUD_MASK_REF", ())


def test_llm_defense_spells_on_zapped_ad_redirected(no_hud):
    ad = _ad(900, 330)
    b = _base(_WT, ad)  # D0 = WT, D1 = AD
    army = _army(("earthquake", "spell", 1), ("freeze", "spell", 1))
    parsed = _parse(b, army, [_deploy(), _spell("lightning", "D1", count=3), _spell("earthquake", "D1"),
                              _spell("freeze", "D1", t=3000)])
    assert [(a.pos, a.note) for a in _spells(parsed.actions, "lightning")] == [((900, 330), "lightning ke AD")]
    eq, = _spells(parsed.actions, "earthquake")
    fr, = _spells(parsed.actions, "freeze")
    assert (eq.pos, eq.note) == (_WT.bbox.center, "earthquake ke WT")
    # tidak ada defense lain yang bebas: tetap ke defense tersisa, bukan ke AD hancur
    assert fr.pos == _WT.bbox.center and fr.pos != ad.bbox.center


def test_llm_defense_spell_on_zapped_ad_falls_back_to_core(no_hud):
    b = _base(_ad(900, 330))
    army = _army(("earthquake", "spell", 1))
    parsed = _parse(b, army, [_deploy(), _spell("lightning", "D0", count=3), _spell("earthquake", "D0")])
    eq, = _spells(parsed.actions, "earthquake")
    assert (eq.pos, eq.note) == (b.core_center, "earthquake ke core")


def test_not_enough_lightning_keeps_other_spell_on_ad(no_hud):
    b = _base(_ad(900, 330))
    army = [dataclasses.replace(s, count=2) if s.name == "lightning" else s
            for s in _army(("earthquake", "spell", 1))]
    parsed = _parse(b, army, [_deploy(), _spell("lightning", "D0", count=2), _spell("earthquake", "D0")])
    assert _spells(parsed.actions, "earthquake")[0].pos == (900, 330)  # AD tidak hancur


def test_rule_based_defense_spells_skip_zapped_ad_then_core(no_hud):
    b = _base(_ad(900, 330), _WT)
    army = _army(("earthquake", "spell", 1), ("freeze", "spell", 1))
    plan = rule_based_plan(b, army)
    targets = {a.unit: (a.pos, a.note) for a in plan.actions if a.type == "spell" and a.unit != "lightning"}
    assert targets["earthquake"] == (_WT.bbox.center, "earthquake ke WT")
    assert targets["freeze"] == (b.core_center, "freeze ke core")  # defense habis -> core, bukan WT lagi
    assert [a.note for a in _spells(plan.actions, "lightning")] == ["lightning ke AD"]


def test_rule_based_defenses_exhausted_go_to_core(no_hud):
    b = _base(_WT)  # tanpa AD: lightning ke WT, spell defense berikutnya tidak menumpuk di WT
    army = _army(("earthquake", "spell", 1), ("freeze", "spell", 1))
    plan = rule_based_plan(b, army)
    t = {a.unit: (a.pos, a.note) for a in plan.actions if a.type == "spell"}
    assert t["lightning"] == (_WT.bbox.center, "lightning ke WT")
    assert t["earthquake"] == (b.core_center, "earthquake ke core")
    assert t["freeze"] == (b.core_center, "freeze ke core")


# ---------- 2. AD di bawah HUD terlalu jauh: tidak di-zap palsu ----------

def test_ad_under_army_bar_unreachable():
    b = _base(_WT, _ad(1200, 1000))  # di bar army: titik aman > 80 px dari AD
    army = sample_army()
    parsed = _parse(b, army, [_deploy(), _spell("lightning", "D1", count=3)])
    zaps = _spells(parsed.actions, "lightning")
    assert zaps and all(a.note == "lightning bukan ke AD: AD tidak terjangkau" for a in zaps)
    assert all("ke AD" not in a.note.replace("bukan ke AD", "") for a in zaps)
    assert all(a.pos == _WT.bbox.center for a in zaps)


def test_unreachable_ad_skipped_for_reachable_one():
    far = _ad(1200, 1000)
    b = _base(far, _ad(1500, 600))
    parsed = _parse(b, sample_army(), [_deploy(), _spell("lightning", "D0", count=3)])
    (z,) = _spells(parsed.actions, "lightning")
    assert (z.pos, z.note) == ((1500, 600), "lightning ke AD")


def test_ad_slightly_under_hud_still_zapped():
    b = _base(_ad(1200, 900))  # bar army mulai y 875: geser ~26 px, masih kena splash
    (z,) = _spells(_parse(b, sample_army(), [_deploy(), _spell("lightning", "D0", count=3)]).actions,
                   "lightning")
    assert z.note == "lightning ke AD" and z.pos != (1200, 900)


# ---------- 3. hero_ability pada t_ms sama selalu sesudah deploy ----------

def test_hero_ability_same_t_after_deploy():
    b, army = sample_base(), sample_army()
    parsed = _parse(b, army, [
        _deploy(),
        {"t_ms": 2000, "type": "hero_ability", "unit": "barbarian_king"},
        {"t_ms": 2000, "type": "deploy", "unit": "barbarian_king", "side": "TL"},
    ])
    assert parsed.dropped == ()
    kinds = [a.type for a in parsed.actions if a.unit == "barbarian_king"]
    assert kinds == ["deploy", "hero_ability"]
    ts = [a.t_ms for a in parsed.actions]
    assert ts == sorted(ts)


# ---------- 3. <think> tanpa penutup ----------

def test_unclosed_think_draft_not_accepted():
    with pytest.raises(PlanError):
        extract_json("<think>draft: " + GOOD)
    assert "actions" not in extract_json('{"reasoning": "x"} <think>coba ' + GOOD)  # draft di think diabaikan
    assert extract_json(GOOD + "\n<think>terpotong")["reasoning"] == "tes"


def test_unclosed_think_triggers_retry():
    b, army = sample_base(), sample_army()
    llm = MockLLM("<think>rencana " + GOOD, GOOD)
    strat = LLMStrategy(llm=llm)
    strat.plan_attack(b, army)
    assert len(llm.calls) == 2 and strat.last_fallback_reason is None


# ---------- 4. retry tanpa assistant kosong + log finish_reason length ----------

@pytest.mark.parametrize("empty", ["", "  \n"])
def test_retry_after_empty_answer_has_no_empty_assistant(empty):
    llm = MockLLM(empty, GOOD)
    strat = LLMStrategy(llm=llm)
    strat.plan_attack(sample_base(), sample_army())
    assert len(llm.calls) == 2 and strat.last_fallback_reason is None
    msgs = llm.calls[1][0]
    assert not any(m["role"] == "assistant" for m in msgs)
    assert [m["role"] for m in msgs] == ["system", "user", "user"]


def test_finish_reason_length_logged(monkeypatch, caplog):
    from strategy import llm as llm_mod

    class _Choice:
        finish_reason = "length"
        message = types.SimpleNamespace(content="<think>panjang")

    class _Client:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(
                create=lambda **kw: types.SimpleNamespace(choices=[_Choice()], usage=None)))

        def with_options(self, **kw):
            return self

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_Client))
    monkeypatch.setenv(config.ENV_BASE_URL, "http://x")
    monkeypatch.setenv(config.ENV_API_KEY, "k")
    monkeypatch.setenv(config.ENV_MODEL, "m")
    call = llm_mod.make_openai_llm(5)
    with caplog.at_level(logging.WARNING, logger="strategy.llm"):
        resp = call([{"role": "user", "content": "x"}], 5)
    assert resp.text == "<think>panjang"
    assert any("finish_reason=length" in r.getMessage() for r in caplog.records)


# ---------- 5. data APK 19.32.4 ----------

def test_apk_catalog_corrections():
    assert lookup_unit("unicorn").movement == "ground"
    sb = lookup_unit("skeleton_barrel")
    assert sb.target_preference == "any" and sb.housing_space == 5
    expected = {"ice_wizard": 4, "battle_ram": 4, "giant_skeleton": 20, "royal_ghost": 8, "party_wizard": 4}
    assert {n: lookup_unit(n).housing_space for n in expected} == expected
