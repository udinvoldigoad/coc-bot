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


def mixed_llm(messages, timeout_s):
    payload = json.loads(fake_llm(messages, timeout_s))
    payload["actions"].append({
        **payload["actions"][0], "unit": "unavailable_test_unit",
    })
    return json.dumps(payload)


@pytest.mark.parametrize("llm, repair_count", [(mixed_llm, 1), (fake_llm, 0)])
def test_summary_records_llm_repairs_without_fallback(llm, repair_count, tmp_path):
    planner = strategy(llm)
    device = ReplayDevice()
    result = app.run_once(device, FakeVision(), planner, FakeExecutor(), debug_out=tmp_path)
    summary = json.loads(result.summary_path.read_text())
    assert result.status == "completed"
    assert summary["repairs"] == planner.last_repairs
    assert len(summary["repairs"]) == repair_count
    assert all(isinstance(reason, str) for reason in summary["repairs"])
    if repair_count:
        assert "unavailable_test_unit" in summary["repairs"][0]
    assert summary["fallback_reason"] is None
    assert device.taps == device.swipes == []


@pytest.mark.parametrize("status", ["skipped", "zoom_required", "error"])
def test_early_stop_summary_ignores_stale_repairs(status, tmp_path):
    planner = strategy(mixed_llm)
    base = sample_base()
    vision = FakeVision(base)
    planner.plan_attack(base, vision.army)
    assert planner.last_repairs
    if status == "skipped":
        base.loot = Loot()
    elif status == "zoom_required":
        base.zoom_ok = False
    else:
        vision.analyze_base = Mock(side_effect=ValueError("broken analysis"))
    device, executor = ReplayDevice(), FakeExecutor()
    if status == "error":
        with pytest.raises(ValueError, match="broken analysis"):
            app.run_once(device, vision, planner, executor, debug_out=tmp_path)
        summary_path = next(tmp_path.glob("cycle_*.json"))
    else:
        result = app.run_once(device, vision, planner, executor, debug_out=tmp_path)
        assert result.plan is None
        summary_path = result.summary_path
    summary = json.loads(summary_path.read_text())
    assert summary["status"] == status
    assert summary["repairs"] == []
    assert planner.last_repairs  # The summary must gate stale strategy state itself.
    assert not executor.executed
    assert device.taps == device.swipes == []


def test_summary_supports_strategy_without_last_repairs(tmp_path):
    planner = FakeStrategy()
    assert not hasattr(planner, "last_repairs")
    result = app.run_once(ReplayDevice(), FakeVision(), planner, FakeExecutor(), debug_out=tmp_path)
    assert result.status == "completed"
    assert json.loads(result.summary_path.read_text())["repairs"] == []


def test_loop_does_not_leak_repairs_into_skipped_cycle(tmp_path, monkeypatch):
    planner = strategy(mixed_llm)
    skipped = sample_base()
    skipped.loot = Loot()
    device, executor = ReplayDevice(), FakeExecutor()
    pipeline = app.Pipeline(device, FakeVision([sample_base(), skipped]), planner, executor)
    build = Mock(return_value=pipeline)
    monkeypatch.setattr(app, "build_pipeline", build)
    monkeypatch.setattr(app.config, "LOOP_DELAY_S", 0)
    assert app.main(["--loop", "--debug-out", str(tmp_path)], max_cycles=2) == 0
    build.assert_called_once()
    summaries = [json.loads(path.read_text()) for path in tmp_path.glob("cycle_*.json")]
    assert len(summaries) == 2
    by_status = {summary["status"]: summary for summary in summaries}
    assert len(by_status["completed"]["repairs"]) == 1
    assert by_status["completed"]["fallback_reason"] is None
    assert by_status["skipped"]["repairs"] == []
    assert len(planner.last_repairs) == 1
    assert len(executor.executed) == 1
    assert device.taps == device.swipes == []


def assert_raw_artifacts(result, output, status, zoom_ok=None):
    from pathlib import Path
    import cv2

    summary = json.loads(result.summary_path.read_text())
    raw = Path(summary["raw_screenshot"])
    assert raw.parent == (output / "raw").resolve()
    assert raw.name.startswith("raw_")
    assert len(raw.stem.rsplit("_", 1)[1]) == 8
    image = cv2.imread(str(raw))
    assert image is not None
    meta = json.loads(raw.with_name(raw.stem + "_meta.json").read_text())
    assert meta["status"] == status
    assert meta["mode"] == "dry-run"
    assert meta["screen_size"] == [image.shape[1], image.shape[0]]
    assert meta["summary_path"] == str(result.summary_path.resolve())
    assert meta["raw_screenshot"] == str(raw)
    assert {"zoom_ok", "hidden_bottom", "loot"} <= meta.keys()
    if zoom_ok is not None:
        assert meta["zoom_ok"] is zoom_ok


@pytest.mark.parametrize("llm", [fake_llm, garbage_llm])
def test_real_replay_writes_plan_overlay_and_summary(llm, tmp_path, caplog, monkeypatch):
    # Fixture loot varies; allow every real base to exercise planning here.
    monkeypatch.setattr(app.config, "MIN_GOLD", 0)
    monkeypatch.setattr(app.config, "MIN_ELIXIR", 0)
    device = ReplayDevice(sorted(DEFAULT_FIXTURE_DIR.glob("*.png"))[0])
    device.screen_size = Mock(side_effect=AssertionError("Size must come from screenshot"))
    with caplog.at_level(logging.INFO):
        result = app.run_once(device, Vision(), strategy(llm), Executor(tmp_path), debug_out=tmp_path)
    assert result.status == "completed"
    assert result.plan.actions
    assert (tmp_path / "battle_plan_overlay.png").is_file()
    summary = json.loads(result.summary_path.read_text())
    assert summary["state_history"] == ["SCOUTING", "ATTACKING", "HOME"]
    assert summary["action_count"] == len(result.plan.actions)
    assert set(summary["timing"]) == set(app.config.TIMING_STAGES)
    assert all(value >= 0 for stage, value in summary["timing"].items() if stage != "screen_size")
    assert bool(summary["fallback_reason"]) == (llm is garbage_llm)
    assert device.taps == device.swipes == []
    assert device.zoom_out_calls == 0
    assert "lewati menunggu layar hasil" in caplog.text
    device.screen_size.assert_not_called()
    assert summary["screen_size_source"] == "screenshot"
    assert summary["timing"]["screen_size"] is None
    assert summary["timing"]["time_to_first_action"] > 0
    assert_raw_artifacts(result, tmp_path, "completed")


def test_portrait_stops_and_main_returns_nonzero(tmp_path, capsys, monkeypatch):
    class PortraitReplay(ReplayDevice):
        def screenshot(self):
            return super().screenshot().transpose(1, 0, 2).copy()

    device = PortraitReplay()
    device.screen_size = Mock(side_effect=AssertionError("No size probe"))
    pipeline = app.Pipeline(device, FakeVision(), FakeStrategy(), FakeExecutor())
    monkeypatch.setattr(app, "build_pipeline", lambda args: pipeline)
    assert app.main(["--debug-out", str(tmp_path)]) != 0
    assert "Buka Clash of Clans dulu" in capsys.readouterr().out
    assert device.screenshot_calls == 1
    device.screen_size.assert_not_called()
    summary_path = next(tmp_path.glob("cycle_*.json"))
    summary = json.loads(summary_path.read_text())
    assert summary["status"] == "portrait"
    assert summary["screen_size"][1] > summary["screen_size"][0]
    assert summary["timing"]["time_to_first_action"] is None
    assert_raw_artifacts(app.RunResult("portrait", 1, summary_path), tmp_path, "portrait")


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
    assert device.screenshot_calls == 1
    assert_raw_artifacts(result, tmp_path, "zoom_required", zoom_ok=False)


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
    assert_raw_artifacts(result, tmp_path, "skipped")


def unready_army():
    from dataclasses import replace
    from core.fakes import sample_army
    return [replace(slot, ready=False) for slot in sample_army()]


def big_loot_base():
    base = sample_base()
    base.loot = Loot(10_000_000, 10_000_000, 1_000_000)
    return base


def home_village_base():
    # Mirrors the user's Home Village dry-run: zoom ok, spawns found, loot 0.
    base = sample_base()
    base.loot = Loot(0, 0, 0)
    return base


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("make_base, army", [
    (home_village_base, []),
    (big_loot_base, []),
    (home_village_base, None),
    (big_loot_base, None),
], ids=["loot0-empty", "bigloot-empty", "loot0-unready", "bigloot-unready"])
def test_not_scouting_stops_without_any_tap(make_base, army, dry_run, tmp_path, capsys, monkeypatch):
    army = unready_army() if army is None else army
    vision = FakeVision(make_base(), army)
    device = ReplayDevice()
    planner = Mock()
    planner.last_repairs = ["stale repair"]
    executor = Mock()
    skip = Mock(side_effect=AssertionError("skip_base must not run"))
    monkeypatch.setattr(app, "skip_base", skip)
    result = app.run_once(device, vision, planner, executor, dry_run=dry_run,
                          debug_out=tmp_path, result_detector=Mock(available=True))
    assert result.status == "not_scouting"
    assert result.exit_code != 0
    assert result.plan is None
    assert app.NOT_SCOUTING_MESSAGE in capsys.readouterr().out
    assert device.taps == device.swipes == []
    assert device.screenshot_calls == 1
    skip.assert_not_called()
    planner.plan_attack.assert_not_called()
    executor.execute.assert_not_called()
    summary = json.loads(result.summary_path.read_text())
    assert summary["status"] == "not_scouting"
    assert summary["repairs"] == []
    assert summary["action_count"] == 0
    assert summary["state_history"] == ["SCOUTING"]
    timing = summary["timing"]
    for stage in ("screenshot", "analyze_base", "detect_army", "raw_write", "total"):
        assert timing[stage] >= 0
    for stage in ("loot", "plan_attack", "time_to_first_action", "execute"):
        assert timing[stage] is None
    raw = summary["raw_screenshot"]
    meta = json.loads(app.Path(raw).with_name(app.Path(raw).stem + "_meta.json").read_text())
    assert meta["status"] == "not_scouting"
    assert meta["zoom_ok"] is True


def test_one_ready_slot_is_enough_to_continue(tmp_path):
    from dataclasses import replace
    army = unready_army()
    army[0] = replace(army[0], ready=True)
    device, executor = ReplayDevice(), FakeExecutor()
    result = app.run_once(device, FakeVision(big_loot_base(), army), FakeStrategy(),
                          executor, debug_out=tmp_path)
    assert result.status == "completed"
    assert len(executor.executed) == 1
    assert device.taps == device.swipes == []


def test_low_loot_checks_army_before_skip(tmp_path, monkeypatch):
    order = []
    vision = FakeVision(home_village_base())
    detect = vision.detect_army
    vision.detect_army = lambda image: order.append("detect_army") or detect(image)
    monkeypatch.setattr(app, "skip_base", lambda *a, **k: order.append("skip_base"))
    result = app.run_once(ReplayDevice(), vision, FakeStrategy(), FakeExecutor(), debug_out=tmp_path)
    assert result.status == "skipped"
    assert result.exit_code == 0
    assert order == ["detect_army", "skip_base"]


def test_loop_stops_on_first_not_scouting_cycle(tmp_path, monkeypatch, capsys):
    device, executor = ReplayDevice(), FakeExecutor()
    pipeline = app.Pipeline(device, FakeVision(home_village_base(), []), FakeStrategy(), executor)
    monkeypatch.setattr(app, "build_pipeline", Mock(return_value=pipeline))
    sleep = Mock(side_effect=AssertionError("Loop must stop before sleeping"))
    monkeypatch.setattr(app.time, "sleep", sleep)
    assert app.main(["--loop", "--debug-out", str(tmp_path)], max_cycles=5) != 0
    assert app.NOT_SCOUTING_MESSAGE in capsys.readouterr().out
    summaries = [json.loads(path.read_text()) for path in tmp_path.glob("cycle_*.json")]
    assert [summary["status"] for summary in summaries] == ["not_scouting"]
    assert device.screenshot_calls == 1
    assert not executor.executed
    assert device.taps == device.swipes == []
    sleep.assert_not_called()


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


def test_raw_write_is_after_executor_and_one_capture_before_it(tmp_path):
    import cv2
    import numpy as np

    fixture = sorted(DEFAULT_FIXTURE_DIR.glob("*.png"))[0]
    device = ReplayDevice(fixture)
    device.screen_size = Mock(side_effect=AssertionError("No size probe"))
    executor = Mock()

    def execute(plan, army, injected_device, dry_run):
        assert dry_run
        assert injected_device is device
        assert device.screenshot_calls == 1
        assert not (tmp_path / "raw").exists()

    executor.execute.side_effect = execute
    result = app.run_once(device, FakeVision(), strategy(), executor, debug_out=tmp_path)
    executor.execute.assert_called_once()
    assert device.screenshot_calls == 1
    summary = json.loads(result.summary_path.read_text())
    assert np.array_equal(cv2.imread(summary["raw_screenshot"]), cv2.imread(str(fixture)))
    assert summary["timing"]["time_to_first_action"] <= summary["timing"]["total"]
    assert summary["timing"]["raw_write"] > 0
    assert device.taps == device.swipes == []


def test_timing_report_handles_old_new_and_unreached_stages(tmp_path, monkeypatch, capsys):
    (tmp_path / "cycle_old.json").write_text(json.dumps({"timing": {"screenshot": 2, "total": 8}}))
    (tmp_path / "cycle_new.json").write_text(json.dumps({"timing": {
        "screenshot": 4, "total": 10, "time_to_first_action": 6}}))
    (tmp_path / "cycle_stopped.json").write_text(json.dumps({"timing": {"time_to_first_action": None}}))
    (tmp_path / "cycle_broken.json").write_text("invalid JSON")
    monkeypatch.setattr(app, "build_pipeline", Mock(side_effect=AssertionError("Report is offline")))
    assert app.main(["--report-timing", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert "3 cycles" in text
    assert "mean_s" in text and "median_s" in text
    rows = {parts[0]: parts[1:] for line in text.splitlines() if (parts := line.split())}
    assert rows["screenshot"] == ["2", "3.000000", "3.000000"]
    assert rows["total"] == ["2", "9.000000", "9.000000"]
    assert rows["time_to_first_action"] == ["1", "6.000000", "6.000000"]


@pytest.mark.parametrize("status, last_stage", [
    ("skipped", "loot"), ("not_scouting", "detect_army"), ("zoom_required", "analyze_base"),
    ("portrait", "screenshot"), ("detector_unavailable", None),
])
def test_stopped_cycle_only_times_reached_stages(status, last_stage, tmp_path, caplog):
    class PortraitReplay(ReplayDevice):
        def screenshot(self):
            return super().screenshot().transpose(1, 0, 2).copy()

    base = sample_base(zoom_ok=status != "zoom_required")
    if status == "skipped":
        base.loot = Loot()
    device = PortraitReplay() if status == "portrait" else ReplayDevice()
    executor = FakeExecutor()
    vision = FakeVision(base, [] if status == "not_scouting" else None)
    with caplog.at_level(logging.INFO):
        result = app.run_once(device, vision, FakeStrategy(), executor,
                              debug_out=tmp_path, dry_run=status != "detector_unavailable",
                              result_detector=Mock(available=False))
    assert result.status == status
    timing = json.loads(result.summary_path.read_text())["timing"]
    stages = app.config.TIMING_PIPELINE_STAGES
    reached = stages[:stages.index(last_stage) + 1] if last_stage else ()
    for stage in app.config.TIMING_STAGES:
        ran = stage in reached or stage == "total" or (
            stage == "raw_write" and status != "detector_unavailable")
        if ran:
            assert timing[stage] >= 0
        else:
            assert timing[stage] is None
            assert f"{stage}=not_run" in caplog.text
    assert not executor.executed
    assert device.taps == device.swipes == []


def test_timing_report_excludes_legacy_unrun_zeroes_by_status(tmp_path, capsys):
    def write(name, status, timing):
        (tmp_path / f"cycle_{name}.json").write_text(json.dumps({
            "status": status, "timing": timing}))

    # A truly measured zero is valid; a historical placeholder zero is not.
    write("completed_old", "completed", dict.fromkeys(app.config.TIMING_STAGES, 2.0))
    write("completed_new", "completed", {"screen_size": None, "screenshot": 0,
          "analyze_base": 4, "loot": 6, "detect_army": 8, "plan_attack": 10,
          "time_to_first_action": 12, "execute": 14, "raw_write": 16, "total": 18})
    for status, measured in (
        ("skipped", {"screenshot": 4, "analyze_base": 6, "loot": 10}),
        ("zoom_required", {"screenshot": 6, "analyze_base": 8}),
        ("portrait", {"screenshot": 8}),
        ("detector_unavailable", {}),
    ):
        old = dict.fromkeys(app.config.TIMING_STAGES, 0.0)
        old.update(measured, raw_write=20, total=22)
        if status == "detector_unavailable":
            old["raw_write"] = 0.0
        write(status, status, old)
    write("skipped_new", "skipped", {"screenshot": 10, "analyze_base": 10,
          "loot": 12, "detect_army": None, "plan_attack": None,
          "time_to_first_action": None, "execute": None})
    write("zoom_new", "zoom_required", {"screenshot": 12, "analyze_base": 12,
          "loot": None, "detect_army": None, "execute": None})

    assert app.timing_report(tmp_path) == 8
    text = capsys.readouterr().out
    assert "completed=2 skipped=2 zoom_required=2" in text
    assert "portrait=1" in text and "detector_unavailable=1" in text
    rows = {parts[0]: parts[1:] for line in text.splitlines() if (parts := line.split())}
    assert rows["screen_size"] == ["1", "2.000000", "2.000000"]
    assert rows["screenshot"] == ["7", "6.000000", "6.000000"]
    assert rows["analyze_base"] == ["6", "7.000000", "7.000000"]
    assert rows["loot"] == ["4", "7.500000", "8.000000"]
    for stage, mean in (("detect_army", 5), ("plan_attack", 6),
                        ("time_to_first_action", 7), ("execute", 8)):
        assert rows[stage] == ["2", f"{mean:.6f}", f"{mean:.6f}"]
    assert rows["raw_write"] == ["5", "15.600000", "20.000000"]
    assert rows["total"] == ["6", "18.000000", "22.000000"]


def test_timing_report_uses_army_first_order_for_versioned_json(tmp_path, capsys):
    def write(name, status, timing, version=app.config.TIMING_VERSION):
        payload = {"status": status, "timing": timing}
        if version is not None:
            payload["timing_version"] = version
        (tmp_path / f"cycle_{name}.json").write_text(json.dumps(payload))

    zeros = dict.fromkeys(app.config.TIMING_STAGES, 0.0)
    # Legacy skipped (no version): detect_army 0.0 is a placeholder, excluded.
    write("skipped_legacy", "skipped", {**zeros, "screenshot": 1, "loot": 3}, version=None)
    # Current skipped: detect_army ran before loot, so it counts.
    write("skipped_new", "skipped", {**zeros, "screenshot": 1, "detect_army": 4, "loot": 5})
    # not_scouting stops after detect_army; later placeholders are excluded.
    write("not_scouting", "not_scouting", {**zeros, "screenshot": 1, "detect_army": 6})
    assert app.timing_report(tmp_path) == 3
    text = capsys.readouterr().out
    assert "skipped=2" in text and "not_scouting=1" in text
    rows = {parts[0]: parts[1:] for line in text.splitlines() if (parts := line.split())}
    assert rows["detect_army"] == ["2", "5.000000", "5.000000"]
    assert rows["loot"] == ["2", "4.000000", "4.000000"]
    assert "plan_attack" not in rows and "execute" not in rows


@pytest.mark.parametrize("status", ["completed", "portrait"])
def test_timing_report_keeps_positive_screen_size_before_t8(status, tmp_path, capsys):
    # Before T8, screen_size captured a full screenshot before orientation checks.
    (tmp_path / "cycle_before_t8.json").write_text(json.dumps({
        "status": status, "timing": {"screen_size": 2.3}}))
    (tmp_path / "cycle_t8.json").write_text(json.dumps({
        "status": status, "screen_size_source": "screenshot",
        "timing": {"screen_size": 0.0}}))
    (tmp_path / "cycle_current.json").write_text(json.dumps({
        "status": status, "screen_size_source": "screenshot",
        "timing": {"screen_size": None}}))
    assert app.timing_report(tmp_path) == 3
    rows = {parts[0]: parts[1:] for line in capsys.readouterr().out.splitlines()
            if (parts := line.split())}
    assert rows["screen_size"] == ["1", "2.300000", "2.300000"]


def live_detector():
    return Mock(available=True, **{"is_result_screen.return_value": True})


def test_dry_run_never_zooms_out_automatically(tmp_path, capsys):
    device, executor = ReplayDevice(), FakeExecutor()
    vision = FakeVision([sample_base(zoom_ok=False), sample_base()])
    result = app.run_once(device, vision, FakeStrategy(), executor, debug_out=tmp_path)
    assert result.status == "zoom_required"
    assert result.exit_code == 1
    assert "zoom out manual" in capsys.readouterr().out
    assert device.zoom_out_calls == 0
    assert device.screenshot_calls == 1
    assert device.taps == device.swipes == []
    summary = json.loads(result.summary_path.read_text())
    assert summary["zoom_out_attempts"] == 0
    assert summary["actions"] == []


def test_live_zoom_out_retry_recovers_after_one_attempt(tmp_path):
    device, executor = ReplayDevice(), FakeExecutor()
    vision = FakeVision([sample_base(zoom_ok=False), sample_base()])
    result = app.run_once(device, vision, FakeStrategy(), executor, dry_run=False,
                          debug_out=tmp_path, result_detector=live_detector())
    assert result.status == "completed"
    assert result.exit_code == 0
    assert device.zoom_out_calls == 1
    assert len(vision.analyzed) == 2
    # Re-analysed frame is the one handed to detect_army/planning.
    assert vision.army_requests[0] is vision.analyzed[1]
    assert len(executor.executed) == 1
    summary = json.loads(result.summary_path.read_text())
    assert summary["zoom_out_attempts"] == 1
    meta_path = app.Path(summary["raw_screenshot"])
    meta = json.loads(meta_path.with_name(meta_path.stem + "_meta.json").read_text())
    assert meta["zoom_ok"] is True


def test_live_zoom_out_retry_gives_up_after_max_attempts(tmp_path, capsys):
    device, executor = ReplayDevice(), FakeExecutor()
    vision = FakeVision(sample_base(zoom_ok=False))
    result = app.run_once(device, vision, FakeStrategy(), executor, dry_run=False,
                          debug_out=tmp_path, result_detector=live_detector())
    assert app.config.MAX_ZOOM_OUT_RETRIES == 2
    assert result.status == "zoom_required"
    assert result.exit_code == 1
    assert "zoom out manual" in capsys.readouterr().out
    assert device.zoom_out_calls == 2
    assert device.screenshot_calls == 3
    assert len(vision.analyzed) == 3
    assert not executor.executed
    assert device.taps == device.swipes == []
    summary = json.loads(result.summary_path.read_text())
    assert summary["zoom_out_attempts"] == 2
    assert summary["actions"] == []


@pytest.mark.parametrize("error", [NotImplementedError("uiautomator2 belum terpasang"),
                                   RuntimeError("pinch gagal")])
def test_live_zoom_out_failure_falls_back_to_manual(error, tmp_path, capsys, caplog):
    device, executor = ReplayDevice(), FakeExecutor()
    device.zoom_out = Mock(side_effect=error)
    vision = FakeVision([sample_base(zoom_ok=False), sample_base()])
    with caplog.at_level(logging.WARNING):
        result = app.run_once(device, vision, FakeStrategy(), executor, dry_run=False,
                              debug_out=tmp_path, result_detector=live_detector())
    assert result.status == "zoom_required"
    assert result.exit_code == 1
    assert "zoom out manual" in capsys.readouterr().out
    assert "zoom_out otomatis gagal" in caplog.text
    device.zoom_out.assert_called_once()
    assert device.screenshot_calls == 1
    assert len(vision.analyzed) == 1
    assert not executor.executed
    assert device.taps == device.swipes == []
    summary = json.loads(result.summary_path.read_text())
    assert summary["zoom_out_attempts"] == 1
    assert summary["actions"] == []


def test_live_production_executor_overlay_from_frame_and_action_log(tmp_path):
    device = ReplayDevice()
    detector = live_detector()
    calls_at_execute_end = []

    class RecordingExecutor(Executor):
        def execute(self, plan, army, device, dry_run=True, *, frame=None, **kwargs):
            assert not dry_run
            assert frame is not None
            super().execute(plan, army, device, dry_run=dry_run, frame=frame, **kwargs)
            calls_at_execute_end.append(device.screenshot_calls)

    result = app.run_once(device, FakeVision(), strategy(), RecordingExecutor(tmp_path),
                          dry_run=False, debug_out=tmp_path, result_detector=detector)
    assert result.status == "completed"
    assert calls_at_execute_end == [1]
    assert (tmp_path / "battle_plan_overlay.png").is_file()
    assert device.taps
    assert device.zoom_out_calls == 0
    # Exactly one more screenshot: the result-screen poll.
    assert device.screenshot_calls == 2
    detector.is_result_screen.assert_called_once()
    summary = json.loads(result.summary_path.read_text())
    assert summary["actions"] == [
        {"t_ms": a.t_ms, "type": a.type, "unit": a.unit,
         "pos": list(a.pos) if a.pos else None, "count": a.count, "note": a.note}
        for a in result.plan.actions]
    deploys = [a for a in summary["actions"] if a["type"] == "deploy"]
    assert deploys and all(len(a["pos"]) == 2 and a["count"] >= 1 for a in deploys)
    assert all("note" in a for a in summary["actions"])
    assert summary["action_count"] == len(summary["actions"])
    assert summary["zoom_out_attempts"] == 0


def test_executor_without_frame_parameter_still_called_without_frame(tmp_path):
    executor = Mock()
    app.run_once(ReplayDevice(), FakeVision(), FakeStrategy(), executor, debug_out=tmp_path)
    assert "frame" not in executor.execute.call_args.kwargs
    assert app.accepts_frame(Executor(tmp_path).execute)
    assert not app.accepts_frame(FakeExecutor().execute)


@pytest.mark.parametrize("status", ["skipped", "not_scouting", "zoom_required", "error"])
def test_early_stop_summary_has_empty_action_log(status, tmp_path):
    base = sample_base(zoom_ok=status != "zoom_required")
    if status == "skipped":
        base.loot = Loot()
    vision = FakeVision(base, [] if status == "not_scouting" else None)
    if status == "error":
        vision.analyze_base = Mock(side_effect=ValueError("broken analysis"))
        with pytest.raises(ValueError):
            app.run_once(ReplayDevice(), vision, FakeStrategy(), FakeExecutor(), debug_out=tmp_path)
        summary_path = next(tmp_path.glob("cycle_*.json"))
    else:
        summary_path = app.run_once(ReplayDevice(), vision, FakeStrategy(), FakeExecutor(),
                                    debug_out=tmp_path).summary_path
    summary = json.loads(summary_path.read_text())
    assert summary["status"] == status
    assert summary["actions"] == []
