"""Real screenshot -> Vision -> offline LLM/fallback -> dry-run Executor."""

import json
import re

import cv2
import pytest

import main as app
from core.contracts import Action, BattlePlan
from executor import Executor
from strategy import LLMStrategy
from strategy.hud import hud_hit, hud_rects
from strategy.notes import ad_zaps_needed
from tests.replay import DEFAULT_FIXTURE_DIR, ReplayDevice, garbage_llm, spell_fake_llm
from vision import Vision


def _strategy(llm):
    def forbidden_factory(timeout_s):
        raise AssertionError("The live LLM factory must not be called in replay tests")

    return LLMStrategy(llm=llm, total_timeout_s=3, llm_factory=forbidden_factory)


@pytest.fixture(scope="module", params=[
    ("base_001.png", 9),
    ("base_006.png", 10),
    ("base_010.png", 11),
    ("base_005.png", None),
], ids=lambda case: case[0])
def analyzed_fixture(request):
    name, level = request.param
    path = DEFAULT_FIXTURE_DIR / name
    image = ReplayDevice(path).screenshot()
    vision = Vision()
    return path, level, vision.analyze_base(image)


def _inside(pos, bbox):
    return bbox.x <= pos[0] <= bbox.x + bbox.w and bbox.y <= pos[1] <= bbox.y + bbox.h


@pytest.mark.parametrize("llm", [spell_fake_llm, garbage_llm], ids=["valid-spells", "fallback"])
def test_real_vision_spell_pipeline(analyzed_fixture, llm, tmp_path, monkeypatch):
    path, level, base = analyzed_fixture
    # Keep fixture expectations strict: a missing/mislabelled TH is a regression.
    if level is None:
        assert base.town_hall is None, base.town_hall
    else:
        assert base.town_hall is not None, f"{path.name}: TownHall{level} was not detected"
        assert base.town_hall.label == f"TownHall{level}"
    assert ad_zaps_needed(base) == (3, level or 11, level is not None)
    ads = [d for d in base.defenses if d.label == "AirDefense"]
    assert ads, f"{path.name}: no AD detected"
    if level is None:
        assert len(ads) == 4
    assert base.zoom_ok is True

    calls = []

    def recorded_llm(messages, timeout_s):
        calls.append(messages)
        return llm(messages, timeout_s)

    strategy = _strategy(recorded_llm)
    device = ReplayDevice(path)
    # Exercise spell planning regardless of this fixture's loot; do not alter
    # Vision's detected values or the production loot filter implementation.
    for minimum in ("MIN_GOLD", "MIN_ELIXIR", "MIN_DARK_ELIXIR"):
        monkeypatch.setattr(app.config, minimum, 0)
    result = app.run_once(device, Vision(), strategy, Executor(debug_out=tmp_path),
                          dry_run=True, debug_out=tmp_path)

    assert result.status == "completed"
    assert result.exit_code == 0
    plan = result.plan
    assert isinstance(plan, BattlePlan)
    assert plan.actions
    assert all(isinstance(action, Action) for action in plan.actions)
    assert plan.actions[-1].type == "end"
    assert calls, "The injected offline LLM must actually be called"
    if llm is spell_fake_llm:
        assert len(calls) == 1
        assert strategy.last_fallback_reason is None
        assert strategy.last_repairs == []
    else:
        assert strategy.last_fallback_reason is not None
        assert "JSON tetap invalid" in strategy.last_fallback_reason

    if level is None:
        system, user = calls[0]
        assert '"TH"' not in system["content"]
        spell_rule = next(line for line in system["content"].splitlines()
                          if line.startswith("- spell: target"))
        assert re.search(r"\bTH\b", spell_rule) is None
        assert "th" not in json.loads(user["content"])

    lightning = [a for a in plan.actions if a.type == "spell" and a.unit == "lightning"]
    assert lightning, plan.actions
    primary = lightning[0]
    assert primary.count == 3
    assert primary.note == "lightning ke AD"
    for action in lightning:
        if action.note == "lightning ke AD":
            assert action.count == 3
            assert any(_inside(action.pos, ad.bbox) for ad in ads), action
            assert action.pos != base.core_center, action

    if llm is garbage_llm:
        spells = {a.unit: a for a in plan.actions if a.type == "spell"}
        assert spells["clone"].note == "clone ke PATH2"
        assert spells["haste"].note == "haste ke PATH1"
        assert all(spells[unit].pos not in {ad.bbox.center for ad in ads}
                   for unit in ("clone", "haste"))

    for action in plan.actions:
        if action.pos is not None:
            assert hud_hit(action.pos, hud_rects(base.screen_size)) is None, action
    overlay = tmp_path / "battle_plan_overlay.png"
    assert overlay.is_file()
    rendered = cv2.imread(str(overlay))
    assert rendered is not None
    assert (rendered.shape[1], rendered.shape[0]) == base.screen_size
    assert device.taps == []
    assert device.swipes == []
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["fallback_reason"] == strategy.last_fallback_reason
    assert summary["action_count"] == len(plan.actions)


def test_zoomed_fixture_requires_manual_zoom_without_planning_or_tapping(tmp_path):
    path = DEFAULT_FIXTURE_DIR.parent / "bases_zoomed" / "zoom_001.png"
    device = ReplayDevice(path)

    def forbidden_llm(messages, timeout_s):
        raise AssertionError("A zoomed base must stop before planning")

    result = app.run_once(device, Vision(), _strategy(forbidden_llm),
                          Executor(debug_out=tmp_path), dry_run=True, debug_out=tmp_path)

    assert result.status == "zoom_required"
    assert result.plan is None
    assert device.taps == []
    assert device.swipes == []
    assert not (tmp_path / "battle_plan_overlay.png").exists()
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["status"] == "zoom_required"
    assert summary["action_count"] == 0
    assert summary["timing"]["detect_army"] is None
    assert summary["timing"]["plan_attack"] is None
    assert summary["timing"]["execute"] is None
