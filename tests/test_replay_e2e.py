"""Real screenshot -> Vision -> offline LLM/fallback -> dry-run Executor."""

import json
import re

import cv2
import pytest

import main as app
from core.contracts import Action, BattlePlan
from executor import Executor
from strategy import LLMStrategy
from strategy.hud import SafeZone, hud_hit, hud_rects
from strategy.notes import ad_zaps_needed
from tests.replay import DEFAULT_FIXTURE_DIR, ReplayDevice, garbage_llm, spell_fake_llm
from vision import Vision
from vision.result_screen import ResultScreenDetector
from vision.screen_state import ScreenStateDetector

RESULTS_FIXTURE_DIR = DEFAULT_FIXTURE_DIR.parent / "results"
ZOOMED_FIXTURE_DIR = DEFAULT_FIXTURE_DIR.parent / "bases_zoomed"
# Interior bounds of the green "Ke Beranda" button on 1600x720 real result fixtures.
GREEN_RETURN_HOME_1600_BOUNDS = (718, 588, 883, 654)
SCOUTING_SCREEN_FIXTURES = (
    DEFAULT_FIXTURE_DIR / "base_001.png",
    DEFAULT_FIXTURE_DIR / "base_005.png",
    DEFAULT_FIXTURE_DIR / "base_006.png",
    DEFAULT_FIXTURE_DIR / "base_010.png",
    DEFAULT_FIXTURE_DIR / "base_025.png",
    DEFAULT_FIXTURE_DIR / "base_054.png",
    ZOOMED_FIXTURE_DIR / "zoom_001.png",
)


class _ScaledReplayDevice(ReplayDevice):
    """Replay a real fixture screenshot scaled to another target device resolution."""

    def __init__(self, fixture_path, size: tuple[int, int]) -> None:
        super().__init__(fixture_path)
        self._target_size = size

    def _load(self, index: int):
        frame = super()._load(index)
        if (frame.shape[1], frame.shape[0]) != self._target_size:
            interp = cv2.INTER_AREA if self._target_size[0] < frame.shape[1] else cv2.INTER_CUBIC
            frame = cv2.resize(frame, self._target_size, interpolation=interp)
            self._frames[index] = frame
        return frame


@pytest.fixture(scope="module")
def shared_vision() -> Vision:
    return Vision()


@pytest.fixture(scope="module")
def shared_state_detector() -> ScreenStateDetector:
    detector = ScreenStateDetector()
    assert detector.available is True
    return detector


@pytest.fixture(scope="module")
def shared_result_detector() -> ResultScreenDetector:
    detector = ResultScreenDetector()
    assert detector.available is True
    return detector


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
    assert len(lightning) == 1, lightning
    primary = lightning[0]
    assert primary.count == 4
    assert primary.note == "lightning ke AD (+1 cadangan)"
    assert any(_inside(primary.pos, ad.bbox) for ad in ads), primary
    assert primary.pos != base.core_center, primary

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


def _assert_inside_return_home_button(pos, size: tuple[int, int]) -> None:
    assert pos is not None
    scale = size[1] / 720.0
    half_w = (GREEN_RETURN_HOME_1600_BOUNDS[2] - GREEN_RETURN_HOME_1600_BOUNDS[0]) / 2.0 * scale
    center_x = size[0] / 2.0
    top_y = GREEN_RETURN_HOME_1600_BOUNDS[1] * scale
    bot_y = GREEN_RETURN_HOME_1600_BOUNDS[3] * scale
    assert center_x - half_w * 0.6 <= pos[0] <= center_x + half_w * 0.6, (pos, size)
    assert top_y + 10 * scale <= pos[1] <= bot_y - 10 * scale, (pos, size)


def test_flexible_army_ablation_end_to_end(tmp_path, monkeypatch):
    path = DEFAULT_FIXTURE_DIR / "base_001.png"
    device = ReplayDevice(path)
    assert device.screen_size() == (2400, 1080)

    hidden_labels = {"dragon", "archer_queen", "clone"}
    vision = Vision()
    original_digits = [t for t in vision.matcher.templates if t.category.endswith("digit")]
    vision.matcher.templates = [
        t for t in vision.matcher.templates if t.label not in hidden_labels
    ]
    assert not ({t.label for t in vision.matcher.templates} & hidden_labels)
    assert [t for t in vision.matcher.templates if t.category.endswith("digit")] == original_digits
    assert {
        t.label for t in vision.matcher.templates if t.category in {"count_digit", "loot_digit"}
    } == set("0123456789")

    calls = []

    def recorded_garbage_llm(messages, timeout_s):
        calls.append(messages)
        return garbage_llm(messages, timeout_s)

    for minimum in ("MIN_GOLD", "MIN_ELIXIR", "MIN_DARK_ELIXIR"):
        monkeypatch.setattr(app.config, minimum, 0)

    strategy = _strategy(recorded_garbage_llm)
    result = app.run_once(
        device,
        vision,
        strategy,
        Executor(tmp_path),
        dry_run=True,
        debug_out=tmp_path,
    )

    assert result.status == "completed"
    assert result.exit_code == 0
    assert device.taps == []
    assert device.swipes == []
    overlay = tmp_path / "battle_plan_overlay.png"
    assert overlay.is_file()
    rendered = cv2.imread(str(overlay))
    assert rendered is not None
    assert (rendered.shape[1], rendered.shape[0]) == (2400, 1080)

    assert calls, "Offline LLM must be invoked before rule-based fallback"
    system_prompt, user_content = calls[0][0]["content"], calls[0][1]["content"]
    user_payload = json.loads(user_content)
    assert ["unknown_troop_1", "troop", 9] in user_payload["army"]
    assert ["unknown_hero_1", "hero", 1] in user_payload["army"]
    assert ["unknown_spell_1", "spell", 2] in user_payload["army"]
    assert "unknown_spell_1" in system_prompt

    plan = result.plan
    assert isinstance(plan, BattlePlan)
    assert plan.actions
    assert plan.actions[-1].type == "end"

    troop_deploys = [
        a for a in plan.actions if a.type == "deploy" and a.unit == "unknown_troop_1"
    ]
    assert 3 <= len(troop_deploys) <= 5, troop_deploys
    assert 3 <= len({a.pos for a in troop_deploys}) <= 5, troop_deploys
    assert sum(a.count for a in troop_deploys) == 9, troop_deploys

    hero_deploys = [
        a for a in plan.actions if a.type == "deploy" and a.unit == "unknown_hero_1"
    ]
    assert len(hero_deploys) == 1, hero_deploys
    assert hero_deploys[0].count == 1
    hero_abilities = [
        a for a in plan.actions if a.type == "hero_ability" and a.unit == "unknown_hero_1"
    ]
    assert len(hero_abilities) == 1, hero_abilities
    assert hero_abilities[0].t_ms > hero_deploys[0].t_ms

    unknown_spells = [
        a for a in plan.actions if a.type == "spell" and a.unit == "unknown_spell_1"
    ]
    assert len(unknown_spells) == 1, unknown_spells
    assert unknown_spells[0].count == 2
    assert "PATH" in unknown_spells[0].note, unknown_spells[0]

    frame = ReplayDevice(path).screenshot()
    base = vision.analyze_base(frame)
    army = vision.detect_army(frame)
    zone = SafeZone(base, army)
    for action in plan.actions:
        if action.pos is not None:
            assert zone.valid(action.pos), action
            assert hud_hit(action.pos, zone.rects) is None, action

    ads = [d for d in base.defenses if d.label == "AirDefense"]
    assert ads
    lightning = [a for a in plan.actions if a.type == "spell" and a.unit == "lightning"]
    assert len(lightning) == 1, lightning
    assert lightning[0].count == 4
    assert lightning[0].note == "lightning ke AD (+1 cadangan)"
    assert any(_inside(lightning[0].pos, ad.bbox) for ad in ads), lightning


@pytest.mark.parametrize(
    "fixture_name",
    ["result_victory_001.jpg", "result_defeat_001.jpg"],
    ids=["victory", "defeat_0star"],
)
@pytest.mark.parametrize(
    "size",
    [(1600, 720), (2400, 1080)],
    ids=["native_1600x720", "2400x1080"],
)
def test_result_screens_victory_and_defeat_e2e(
    fixture_name,
    size,
    shared_vision,
    shared_state_detector,
    shared_result_detector,
    tmp_path,
    monkeypatch,
):
    result_path = RESULTS_FIXTURE_DIR / fixture_name
    assert result_path.is_file(), f"Missing real result fixture: {result_path}"

    device = ReplayDevice(result_path) if size == (1600, 720) else _ScaledReplayDevice(result_path, size)
    assert device.screen_size() == size
    img = (
        ReplayDevice(result_path).screenshot()
        if size == (1600, 720)
        else _ScaledReplayDevice(result_path, size).screenshot()
    )
    assert (img.shape[1], img.shape[0]) == size

    obs = shared_state_detector.classify(img)
    assert obs.state == "result", obs
    assert obs.action_pos is not None
    _assert_inside_return_home_button(obs.action_pos, size)

    is_result, return_home_pos = shared_result_detector.detect(img)
    assert is_result is True
    assert obs.action_pos == return_home_pos

    for minimum in ("MIN_GOLD", "MIN_ELIXIR", "MIN_DARK_ELIXIR"):
        monkeypatch.setattr(app.config, minimum, 0)

    def forbidden_llm(messages, timeout_s):
        raise AssertionError(f"Result screen {fixture_name} at {size} must stop before planning")

    result = app.run_once(
        device,
        shared_vision,
        _strategy(forbidden_llm),
        Executor(tmp_path),
        dry_run=True,
        debug_out=tmp_path,
    )

    assert result.status in ("zoom_required", "not_scouting")
    assert result.exit_code != 0
    assert device.taps == []
    assert device.swipes == []
    assert result.plan is None
    assert not (tmp_path / "battle_plan_overlay.png").exists()
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["status"] == result.status
    assert summary["action_count"] == 0


@pytest.mark.parametrize(
    "path",
    SCOUTING_SCREEN_FIXTURES,
    ids=lambda p: f"{p.parent.name}/{p.stem}",
)
def test_scouting_bases_not_misclassified_as_ui(
    path,
    shared_vision,
    shared_state_detector,
    shared_result_detector,
):
    assert path.is_file(), f"Missing real scouting fixture: {path}"
    img = ReplayDevice(path).screenshot()

    obs = shared_state_detector.classify(img)
    assert obs.state == "unknown", (path.name, obs)
    assert obs.action_pos is None
    assert shared_result_detector.is_result_screen(img) is False
    assert shared_result_detector.return_home_button_pos(img) is None

    army = shared_vision.detect_army(img)
    assert len(army) == 8, (path.name, army)
    assert sum(1 for slot in army if slot.ready) == 8, (path.name, army)
    assert all(slot.ready and slot.count > 0 for slot in army), (path.name, army)
