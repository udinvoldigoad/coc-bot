import cv2
import pytest

from core.contracts import Action, BattlePlan
from executor import Executor
from strategy import LLMStrategy
from tests.replay import DEFAULT_FIXTURE_DIR, ReplayDevice, fake_llm, garbage_llm
from vision import Vision

FIXTURES = sorted(DEFAULT_FIXTURE_DIR.glob("*.png"))[:5]


def _strategy(llm):
    def forbidden_factory(timeout_s):
        raise AssertionError("The live LLM factory must not be called in replay tests")

    return LLMStrategy(llm=llm, total_timeout_s=3, llm_factory=forbidden_factory)


def _replay_plan(fixture, llm):
    device = ReplayDevice(fixture)
    image = device.screenshot()
    vision = Vision()
    base = vision.analyze_base(image)
    army = vision.detect_army(image)
    plan = _strategy(llm).plan_attack(base, army)
    return device, army, plan


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda path: path.name)
def test_fixture_replays_through_real_pipeline_without_tapping(fixture, tmp_path):
    device, army, plan = _replay_plan(fixture, fake_llm)

    assert isinstance(plan, BattlePlan)
    assert plan.actions
    assert all(isinstance(action, Action) for action in plan.actions)
    assert plan.actions[-1].type == "end"

    Executor(debug_out=tmp_path).execute(plan, army, device, dry_run=True)

    overlay = tmp_path / "battle_plan_overlay.png"
    assert overlay.is_file()
    assert cv2.imread(str(overlay)) is not None
    assert device.taps == []


def test_invalid_llm_response_falls_back_to_valid_rule_based_plan(tmp_path):
    fixture = FIXTURES[0]
    device, army, plan = _replay_plan(fixture, garbage_llm)

    assert isinstance(plan, BattlePlan)
    assert plan.actions
    assert plan.actions[-1].type == "end"

    Executor(debug_out=tmp_path).execute(plan, army, device, dry_run=True)

    assert (tmp_path / "battle_plan_overlay.png").is_file()
    assert device.taps == []
