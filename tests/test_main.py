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
    assert app.main(["--live"], input_fn=lambda prompt: answer,
                    result_detector_factory=lambda: Mock(available=True)) != 0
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


def test_live_rejected_before_confirmation_and_wiring(monkeypatch, capsys):
    import device
    build = Mock(side_effect=AssertionError("No pipeline allowed"))
    adb = Mock(side_effect=AssertionError("No device allowed"))
    confirm = Mock(side_effect=AssertionError("No prompt allowed"))
    monkeypatch.setattr(app, "build_pipeline", build)
    monkeypatch.setattr(device, "ADBDevice", adb)
    assert app.main(["--live"], input_fn=confirm,
                    result_detector_factory=lambda: Mock(available=False)) != 0
    assert capsys.readouterr().out.strip() == app.LIVE_DETECTOR_REQUIRED
    build.assert_not_called()
    adb.assert_not_called()
    confirm.assert_not_called()


@pytest.mark.parametrize("argv, message", [
    (["--live-wait-fixed"], "wajib dipakai bersama --live"),
    (["--live", "--live-wait-fixed", "--loop"], "tidak boleh bersama --loop"),
])
def test_fixed_wait_rejects_invalid_cli_combinations(argv, message, capsys):
    with pytest.raises(SystemExit) as exc:
        app.main(argv)
    assert exc.value.code != 0
    assert message in capsys.readouterr().err


def test_fixed_wait_skips_detector_but_still_requires_confirmation(monkeypatch, capsys):
    detector = Mock(side_effect=AssertionError("Detector not needed"))
    build = Mock(side_effect=AssertionError("Cancelled before pipeline"))
    monkeypatch.setattr(app, "build_pipeline", build)
    assert app.main(["--live", "--live-wait-fixed"], input_fn=lambda _: "tidak",
                    result_detector_factory=detector) != 0
    assert "dibatalkan" in capsys.readouterr().out
    detector.assert_not_called()
    build.assert_not_called()


def test_fixed_wait_cli_runs_one_cycle(monkeypatch, tmp_path):
    detector = Mock(side_effect=AssertionError("Detector not needed"))
    pipeline = app.Pipeline(ReplayDevice(), FakeVision(), strategy(), FakeExecutor())
    monkeypatch.setattr(app, "build_pipeline", lambda _: pipeline)
    run = Mock(return_value=app.RunResult("completed", 0, tmp_path / "summary.json"))
    monkeypatch.setattr(app, "run_once", run)
    assert app.main(["--live", "--live-wait-fixed"], input_fn=lambda _: "ya",
                    result_detector_factory=detector) == 0
    run.assert_called_once()
    assert run.call_args.kwargs["live_wait_fixed"] is True
    assert run.call_args.kwargs["dry_run"] is False
    detector.assert_not_called()


class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.mark.parametrize("execute_duration", [0, 30, 190])
def test_fixed_wait_captures_result_without_actions_after_execute(
        execute_duration, tmp_path, monkeypatch, caplog):
    from datetime import datetime
    import cv2

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 4, 12, 0, 0, tzinfo=tz)

    monkeypatch.setattr(app, "datetime", FixedDateTime)
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    old_file = results_dir / "result_20261204_120000.png"
    # An existing real screenshot must survive a timestamp collision unchanged.
    old_file.write_bytes(sorted(DEFAULT_FIXTURE_DIR.glob("*.png"))[0].read_bytes())
    original = old_file.read_bytes()
    device = ReplayDevice()
    clock = FakeClock()
    calls_at_execute_end = []

    class RecordingExecutor(Executor):
        def execute(self, plan, army, device, dry_run=True):
            assert not dry_run
            assert clock.now == 100
            # fake_llm generates t=0 deploy/end, so the real executor never sleeps.
            assert all(action.t_ms == 0 for action in plan.actions)
            super().execute(plan, army, device, dry_run=dry_run)
            clock.now += execute_duration
            calls_at_execute_end.append((len(device.taps), len(device.swipes), device.screenshot_calls))

    with caplog.at_level(logging.INFO):
        result = app.run_once(device, FakeVision(), strategy(), RecordingExecutor(tmp_path),
                              dry_run=False, live_wait_fixed=True, debug_out=tmp_path,
                              results_dir=results_dir, clock=clock, sleep=clock.sleep)
    assert result.status == "completed"
    taps, swipes, screenshots = calls_at_execute_end[0]
    assert taps > 0
    assert len(device.taps) == taps
    assert len(device.swipes) == swipes == 0
    assert device.screenshot_calls == screenshots + 1
    assert sum(clock.sleeps) == max(0, 185 - execute_duration)
    assert clock.now == 100 + max(185, execute_duration)
    if execute_duration > 185:
        assert not clock.sleeps
    assert old_file.read_bytes() == original
    summary = json.loads(result.summary_path.read_text())
    assert summary["mode"] == "live-wait-fixed"
    assert summary["battle_start"] == 100
    assert summary["wait_duration_s"] == max(0, 185 - execute_duration)
    assert summary["state_history"] == ["SCOUTING", "ATTACKING", "HOME"]
    assert summary["state_events"][-1]["reason"] == "live-wait-fixed: selesai menunggu 185s, tanpa tap"
    assert len(summary["result_screenshots"]) == 1
    saved = results_dir / "result_20261204_120000_1.png"
    assert summary["result_screenshots"] == [str(saved.resolve())]
    assert cv2.imread(str(saved)) is not None
    assert "Mode live-wait-fixed: tidak akan tap setelah action terakhir; tunggu 185s; " in caplog.text


def test_direct_live_rejected_before_device_access(tmp_path, capsys):
    device = Mock(side_effect=AssertionError("No device access"))
    result = app.run_once(device, FakeVision(), strategy(), FakeExecutor(),
                          dry_run=False, debug_out=tmp_path,
                          result_detector=Mock(available=False))
    assert result.status == "detector_unavailable"
    assert result.exit_code != 0
    assert app.LIVE_DETECTOR_REQUIRED in capsys.readouterr().out
    assert not device.mock_calls
