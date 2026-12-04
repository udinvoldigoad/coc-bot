import json
import logging
from unittest.mock import Mock

import pytest

import main as app
from core.contracts import Loot
from core.fakes import FakeDevice, FakeExecutor, FakeStrategy, FakeVision, sample_base
from executor import Executor
from strategy import LLMStrategy
from tests.replay import DEFAULT_FIXTURE_DIR, ReplayDevice, fake_llm, garbage_llm
from vision import Vision


def strategy(llm=fake_llm):
    def forbidden_factory(timeout_s):
        raise AssertionError("Live LLM factory forbidden")
    return LLMStrategy(llm=llm, total_timeout_s=3, llm_factory=forbidden_factory)


@pytest.mark.parametrize("llm", [fake_llm, garbage_llm])
def test_real_replay_writes_plan_overlay_and_summary(llm, tmp_path, caplog, monkeypatch):
    # Fixture loot varies; allow every real base to exercise planning here.
    monkeypatch.setattr(app.config, "MIN_GOLD", 0)
    monkeypatch.setattr(app.config, "MIN_ELIXIR", 0)
    device = ReplayDevice(sorted(DEFAULT_FIXTURE_DIR.glob("*.png"))[0])
    with caplog.at_level(logging.INFO):
        result = app.run_once(device, Vision(), strategy(llm), Executor(tmp_path), debug_out=tmp_path)
    assert result.status == "completed"
    assert result.plan.actions
    assert (tmp_path / "battle_plan_overlay.png").is_file()
    summary = json.loads(result.summary_path.read_text())
    assert summary["state_history"] == ["SCOUTING", "ATTACKING", "HOME"]
    assert summary["action_count"] == len(result.plan.actions)
    assert set(summary["timing"]) == set(app.config.TIMING_STAGES)
    assert all(value >= 0 for value in summary["timing"].values())
    assert bool(summary["fallback_reason"]) == (llm is garbage_llm)
    assert device.taps == device.swipes == []
    assert device.zoom_out_calls == 0
    assert "lewati menunggu layar hasil" in caplog.text


def test_portrait_stops_and_main_returns_nonzero(tmp_path, capsys, monkeypatch):
    device = FakeDevice(screen_size=(1080, 2400))
    pipeline = app.Pipeline(device, FakeVision(), FakeStrategy(), FakeExecutor())
    monkeypatch.setattr(app, "build_pipeline", lambda args: pipeline)
    assert app.main(["--debug-out", str(tmp_path)]) != 0
    assert "Buka Clash of Clans dulu" in capsys.readouterr().out
    assert not device.calls
    assert json.loads(next(tmp_path.glob("cycle_*.json")).read_text())["status"] == "portrait"


def test_zoom_requires_manual_action(tmp_path, capsys):
    device = ReplayDevice()
    executor = FakeExecutor()
    result = app.run_once(device, FakeVision(sample_base(zoom_ok=False)), FakeStrategy(),
                          executor, debug_out=tmp_path)
    assert result.status == "zoom_required"
    assert "zoom out manual" in capsys.readouterr().out
    assert not executor.executed
    assert device.zoom_out_calls == 0
    assert device.taps == device.swipes == []


def test_low_loot_logs_skip_without_attack(tmp_path, caplog):
    base = sample_base()
    base.loot = Loot()
    device, executor = ReplayDevice(), FakeExecutor()
    with caplog.at_level(logging.INFO):
        result = app.run_once(device, FakeVision(base), FakeStrategy(), executor, debug_out=tmp_path)
    assert result.status == "skipped"
    assert "akan skip" in caplog.text
    assert not executor.executed
    assert device.taps == device.swipes == []


@pytest.mark.parametrize("answer", ["tidak", "YA", " ya", "ya ", ""])
def test_live_requires_exact_confirmation_before_wiring(answer, monkeypatch, capsys):
    build = Mock(side_effect=AssertionError("Must cancel before constructing device"))
    monkeypatch.setattr(app, "build_pipeline", build)
    assert app.main(["--live"], input_fn=lambda prompt: answer) != 0
    assert "dibatalkan" in capsys.readouterr().out
    build.assert_not_called()


def test_loop_reuses_strategy_and_builds_once(tmp_path, monkeypatch):
    planner = FakeStrategy()
    device = ReplayDevice()
    build = Mock(return_value=app.Pipeline(device, FakeVision(), planner, FakeExecutor()))
    monkeypatch.setattr(app, "build_pipeline", build)
    monkeypatch.setattr(app.config, "LOOP_DELAY_S", 0)
    assert app.main(["--loop", "--debug-out", str(tmp_path)], max_cycles=2) == 0
    build.assert_called_once()
    assert len(planner.requests) == 2
    assert len(list(tmp_path.glob("cycle_*.json"))) == 2
    assert not device.taps


@pytest.mark.parametrize("missing", [False, True])
def test_startup_client_constructed_once_and_failure_falls_back(tmp_path, monkeypatch, missing):
    import strategy.llm as llm_module
    factory = Mock(side_effect=RuntimeError("env belum diisi")) if missing else Mock(return_value=fake_llm)
    monkeypatch.setattr(llm_module, "make_openai_llm", factory)
    monkeypatch.setattr(llm_module, "resolve_timeout", lambda: 3)
    args = app.make_parser().parse_args(["--serial", "example", "--debug-out", str(tmp_path)])
    pipeline = app.build_pipeline(args)
    assert pipeline.device.serial == "example"
    for _ in range(2):
        plan = pipeline.strategy.plan_attack(sample_base(), FakeVision().army)
        assert plan.actions
        assert bool(pipeline.strategy.last_fallback_reason) == missing
    factory.assert_called_once_with(3)


def test_stage_error_still_writes_summary(tmp_path):
    vision = Mock()
    vision.analyze_base.side_effect = ValueError("broken analysis")
    with pytest.raises(ValueError, match="broken analysis"):
        app.run_once(ReplayDevice(), vision, FakeStrategy(), FakeExecutor(), debug_out=tmp_path)
    summary = json.loads(next(tmp_path.glob("cycle_*.json")).read_text())
    assert summary["status"] == "error"
    assert summary["error"] == "ValueError: broken analysis"
