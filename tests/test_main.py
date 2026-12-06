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


@pytest.mark.parametrize("error, expected_attempts", [
    (NotImplementedError("uiautomator2 belum terpasang"), 1),
    (RuntimeError("pinch gagal"), 2),
])
def test_live_zoom_out_failure_falls_back_to_manual(error, expected_attempts, tmp_path, capsys, caplog):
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
    assert device.zoom_out.call_count == expected_attempts
    assert device.screenshot_calls == 1
    assert len(vision.analyzed) == 1
    assert not executor.executed
    assert device.taps == device.swipes == []
    summary = json.loads(result.summary_path.read_text())
    assert summary["zoom_out_attempts"] == expected_attempts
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


# ---------- T34: --auto-nav integration tests (100% offline) ----------

NAV_BUTTONS = {
    "home": (120, 920),
    "attack_menu": (700, 700),
    "result": (905, 900),
}


def _fixture_frame():
    import cv2

    image = cv2.imread(str(sorted(DEFAULT_FIXTURE_DIR.glob("*.png"))[0]), cv2.IMREAD_COLOR)
    assert image is not None
    return image


class ScriptedScreenDetector:
    """Offline ScreenStateDetector keyed by frame identity."""

    def __init__(self, state_by_frame_id, *, available=True):
        self.available = available
        self._state_by_frame_id = state_by_frame_id
        self.calls = []

    def classify(self, frame):
        from vision.screen_state import ScreenObservation

        raw_state = self._state_by_frame_id.get(id(frame), "unknown")
        self.calls.append(raw_state)
        state = "unknown" if raw_state == "scouting" else raw_state
        return ScreenObservation(state, 1.0 if state != "unknown" else 0.0, NAV_BUTTONS.get(state))


class ScriptedResultDetector:
    """Offline ResultScreenDetector keyed by frame identity."""

    def __init__(self, result_frame_ids, *, available=True):
        self.available = available
        self._result_frame_ids = set(result_frame_ids)
        self.calls = 0

    def is_result_screen(self, frame):
        self.calls += 1
        return id(frame) in self._result_frame_ids


@pytest.mark.parametrize("argv, message", [
    (["--auto-nav", "--live-wait-fixed"], "--live-wait-fixed"),
    (["--live", "--auto-nav", "--live-wait-fixed"], "--live-wait-fixed"),
    (["--auto-nav", "--report-timing", "debug_out"], "--auto-nav"),
])
def test_auto_nav_rejects_invalid_cli_combinations(argv, message, capsys):
    with pytest.raises(SystemExit) as exc:
        app.main(argv)
    assert exc.value.code != 0
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("argv", [
    ["--once", "--auto-nav"],
    ["--live", "--auto-nav"],
])
def test_auto_nav_rejected_before_confirmation_and_wiring_when_detector_unavailable(
        argv, monkeypatch, capsys):
    import device

    build = Mock(side_effect=AssertionError("No pipeline allowed"))
    adb = Mock(side_effect=AssertionError("No device allowed"))
    confirm = Mock(side_effect=AssertionError("No prompt allowed"))
    monkeypatch.setattr(app, "build_pipeline", build)
    monkeypatch.setattr(device, "ADBDevice", adb)
    rc = app.main(
        argv,
        input_fn=confirm,
        result_detector_factory=lambda: Mock(available=True),
        screen_detector_factory=lambda: Mock(available=False),
    )
    assert rc == 1
    assert app.NAV_DETECTOR_REQUIRED in capsys.readouterr().out
    build.assert_not_called()
    adb.assert_not_called()
    confirm.assert_not_called()


def test_live_auto_nav_confirmation_prompt_mentions_ui_navigation_and_requires_exact_ya(
        monkeypatch, capsys):
    prompts = []
    build = Mock(side_effect=AssertionError("Must cancel before wiring"))
    monkeypatch.setattr(app, "build_pipeline", build)

    def capture_prompt(prompt):
        prompts.append(prompt)
        return "YA"

    rc = app.main(
        ["--live", "--auto-nav"],
        input_fn=capture_prompt,
        result_detector_factory=lambda: Mock(available=True),
        screen_detector_factory=lambda: Mock(available=True),
    )
    assert rc == 1
    assert len(prompts) == 1
    assert "navigasi UI otomatis" in prompts[0]
    assert 'Ketik persis "ya"' in prompts[0]
    assert "dibatalkan" in capsys.readouterr().out
    build.assert_not_called()


def test_direct_run_once_auto_nav_unavailable_detector_never_touches_device(tmp_path, capsys):
    device = Mock(side_effect=AssertionError("No device access"))
    result = app.run_once(
        device,
        FakeVision(),
        FakeStrategy(),
        FakeExecutor(),
        dry_run=True,
        debug_out=tmp_path,
        auto_nav=True,
        screen_detector=Mock(available=False),
    )
    assert result.status == "nav_detector_unavailable"
    assert result.exit_code == 1
    assert app.NAV_DETECTOR_REQUIRED in capsys.readouterr().out
    assert not device.mock_calls
    summary = json.loads(result.summary_path.read_text())
    assert summary["status"] == "nav_detector_unavailable"
    assert summary["auto_nav"] is True
    assert summary["nav_taps"] == 0
    assert summary["nav_last_state"] is None


@pytest.mark.parametrize("state", ["home", "attack_menu", "result"])
def test_once_auto_nav_dry_run_never_taps(state, tmp_path, monkeypatch):
    frame = _fixture_frame()
    device = FakeDevice(frames=[frame])
    screen_detector = ScriptedScreenDetector({id(frame): state})
    executor = FakeExecutor()
    pipeline = app.Pipeline(
        device, FakeVision(), FakeStrategy(), executor, screen_detector=screen_detector,
    )
    monkeypatch.setattr(app, "build_pipeline", Mock(return_value=pipeline))
    rc = app.main(
        ["--once", "--auto-nav", "--debug-out", str(tmp_path)],
        screen_detector_factory=lambda: screen_detector,
    )
    assert rc == 0
    assert device.taps == []
    assert device.swipes == []
    assert not executor.executed
    summary_path = next(tmp_path.glob("cycle_*.json"))
    summary = json.loads(summary_path.read_text())
    assert summary["status"] == "dry_run_nav"
    assert summary["auto_nav"] is True
    assert summary["nav_taps"] == 0
    assert summary["nav_last_state"] == state
    assert summary["raw_screenshot"] is not None
    assert_raw_artifacts(app.RunResult("dry_run_nav", 0, summary_path), tmp_path, "dry_run_nav")


def test_loop_live_auto_nav_two_full_cycles(tmp_path, monkeypatch):
    base_frame = _fixture_frame()
    home_frame = base_frame.copy()
    attack_menu_frame = base_frame.copy()
    scouting_frame = base_frame.copy()
    result_wait_frame = base_frame.copy()
    result_nav_frame = base_frame.copy()
    home_after_frame = base_frame.copy()

    # One full cycle: home -> attack_menu -> scouting -> attack -> result -> Return Home -> home.
    # Include the settled scouting capture: 7 frames per cycle, 14 screenshots total.
    frames = [
        home_frame,
        attack_menu_frame,
        scouting_frame,
        scouting_frame,
        result_wait_frame,
        result_nav_frame,
        home_after_frame,
    ]
    device = FakeDevice(frames=frames)
    state_by_id = {
        id(home_frame): "home",
        id(attack_menu_frame): "attack_menu",
        id(scouting_frame): "scouting",
        id(result_wait_frame): "result",
        id(result_nav_frame): "result",
        id(home_after_frame): "home",
    }
    screen_detector = ScriptedScreenDetector(state_by_id)
    result_detector = ScriptedResultDetector({id(result_wait_frame), id(result_nav_frame)})

    base = sample_base()
    vision = FakeVision(base)
    original_detect_army = vision.detect_army
    vision.detect_army = lambda img: original_detect_army(img) if id(img) == id(scouting_frame) else []

    planner = strategy(fake_llm)
    executor = FakeExecutor()
    pipeline = app.Pipeline(
        device, vision, planner, executor,
        result_detector=result_detector,
        screen_detector=screen_detector,
    )

    monkeypatch.setattr(app, "build_pipeline", Mock(return_value=pipeline))
    monkeypatch.setattr(app.config, "LOOP_DELAY_S", 0)
    monkeypatch.setattr(app.time, "sleep", lambda _: None)

    rc = app.main(
        ["--loop", "--live", "--auto-nav", "--debug-out", str(tmp_path)],
        input_fn=lambda _: "ya",
        max_cycles=2,
        result_detector_factory=lambda: result_detector,
        screen_detector_factory=lambda: screen_detector,
    )
    assert rc == 0
    assert len(executor.executed) == 2

    summaries = sorted(
        (json.loads(path.read_text()) for path in tmp_path.glob("cycle_*.json")),
        key=lambda item: item["timestamp"],
    )
    assert len(summaries) == 2
    for summary in summaries:
        assert summary["status"] == "completed"
        assert summary["auto_nav"] is True
        assert summary["nav_taps"] == 3
        assert summary["nav_last_state"] == "home"
        assert summary["state_history"] == ["SCOUTING", "ATTACKING", "RESULT", "HOME"]
        assert summary["state_events"][-1]["reason"] == "layar home terdeteksi"
        assert summary["action_count"] >= 1

    # Verify exact tap sequence per cycle:
    # Home Attack -> Find Match -> Battle (slot tap + deploy tap) -> Return Home.
    plan = executor.executed[0][0]
    slots = {slot.name: slot for slot in vision.army}
    battle_taps = []
    for action in plan.actions:
        if action.type in ("deploy", "spell"):
            battle_taps.append(slots[action.unit].slot_pos)
            battle_taps.extend([action.pos] * action.count)
    expected_cycle_taps = [
        NAV_BUTTONS["home"],
        NAV_BUTTONS["attack_menu"],
        *battle_taps,
        NAV_BUTTONS["result"],
    ]
    assert device.taps == expected_cycle_taps * 2
    # 7 screenshots per cycle, including the scouting settle capture.
    screenshot_calls = sum(1 for call in device.calls if call.name == "screenshot")
    assert screenshot_calls == 14


def test_loop_live_auto_nav_permanent_unknown_stops_cycle_one_without_taps(tmp_path, monkeypatch):
    unknown_frame = _fixture_frame()
    device = FakeDevice(frames=[unknown_frame])
    screen_detector = ScriptedScreenDetector({id(unknown_frame): "unknown"})
    result_detector = ScriptedResultDetector(set())
    vision = FakeVision(sample_base(), army=[])
    executor = FakeExecutor()
    pipeline = app.Pipeline(
        device, vision, FakeStrategy(), executor,
        result_detector=result_detector,
        screen_detector=screen_detector,
    )
    monkeypatch.setattr(app, "build_pipeline", Mock(return_value=pipeline))
    monkeypatch.setattr(app.config, "LOOP_DELAY_S", 0)
    monkeypatch.setattr(app.time, "sleep", lambda _: None)

    rc = app.main(
        ["--loop", "--live", "--auto-nav", "--debug-out", str(tmp_path)],
        input_fn=lambda _: "ya",
        max_cycles=3,
        result_detector_factory=lambda: result_detector,
        screen_detector_factory=lambda: screen_detector,
    )
    assert rc == 1
    assert device.taps == []
    assert not executor.executed
    summaries = [json.loads(path.read_text()) for path in tmp_path.glob("cycle_*.json")]
    assert len(summaries) == 1
    assert summaries[0]["status"] == "nav_timeout"
    assert summaries[0]["auto_nav"] is True
    assert summaries[0]["nav_taps"] == 0
    assert summaries[0]["nav_last_state"] == "unknown"


def test_live_without_auto_nav_never_calls_navigation_helpers(tmp_path, monkeypatch):
    nav_spy = Mock(side_effect=AssertionError("navigate_to_scouting must not be called"))
    home_spy = Mock(side_effect=AssertionError("tap_return_home must not be called"))
    monkeypatch.setattr(app, "navigate_to_scouting", nav_spy)
    monkeypatch.setattr(app, "tap_return_home", home_spy)

    device = ReplayDevice()
    executor = FakeExecutor()
    detector = live_detector()
    pipeline = app.Pipeline(device, FakeVision(), strategy(), executor, result_detector=detector)
    monkeypatch.setattr(app, "build_pipeline", Mock(return_value=pipeline))

    rc = app.main(
        ["--once", "--live", "--debug-out", str(tmp_path)],
        input_fn=lambda _: "ya",
        result_detector_factory=lambda: detector,
    )
    assert rc == 0
    nav_spy.assert_not_called()
    home_spy.assert_not_called()
    summary = json.loads(next(tmp_path.glob("cycle_*.json")).read_text())
    assert summary["status"] == "completed"
    assert summary["auto_nav"] is False
    assert summary["nav_taps"] == 0
    assert summary["nav_last_state"] is None
    assert summary["state_events"][-1]["reason"] == "result observed; no navigation action sent"


def test_auto_nav_portrait_during_nav_and_return_home_stops_with_nonzero(tmp_path, capsys):
    base_frame = _fixture_frame()
    portrait = base_frame.transpose(1, 0, 2).copy()

    # Case 1: portrait during navigate_to_scouting
    dev1 = FakeDevice(frames=[portrait])
    res1 = app.run_once(
        dev1, FakeVision(), FakeStrategy(), FakeExecutor(),
        dry_run=False, debug_out=tmp_path / "c1",
        result_detector=live_detector(),
        auto_nav=True,
        screen_detector=ScriptedScreenDetector({}),
        clock=FakeClock(), sleep=lambda _: None,
    )
    assert res1.status == "portrait"
    assert res1.exit_code == 1
    assert "Buka Clash of Clans dulu" in capsys.readouterr().out
    assert dev1.taps == []

    # Case 2: portrait during tap_return_home after attack
    scouting = base_frame.copy()
    result_wait = base_frame.copy()
    dev2 = FakeDevice(frames=[scouting, result_wait, portrait])
    clock = FakeClock()
    res2 = app.run_once(
        dev2, FakeVision(), strategy(), FakeExecutor(),
        dry_run=False, debug_out=tmp_path / "c2",
        result_detector=ScriptedResultDetector({id(result_wait)}),
        auto_nav=True,
        screen_detector=ScriptedScreenDetector({id(scouting): "scouting"}),
        clock=clock, sleep=clock.sleep,
    )
    assert res2.status == "portrait"
    assert res2.exit_code == 1
    assert "Buka Clash of Clans dulu" in capsys.readouterr().out
    summary = json.loads(res2.summary_path.read_text())
    assert summary["status"] == "portrait"
    assert summary["state_history"] == ["SCOUTING", "ATTACKING", "RESULT", "HOME"]
    assert summary["state_events"][-1]["reason"] == "layar portrait"


def test_timing_report_excludes_auto_nav_early_stop_statuses(tmp_path, capsys):
    zeros = dict.fromkeys(app.config.TIMING_STAGES, 0.0)
    for status in ("dry_run_nav", "nav_timeout", "nav_detector_unavailable"):
        payload = {"status": status, "timing_version": app.config.TIMING_VERSION, "timing": {**zeros, "total": 1.0}}
        if status == "dry_run_nav":
            payload["timing"]["raw_write"] = 0.5
        (tmp_path / f"cycle_{status}.json").write_text(json.dumps(payload))
    assert app.timing_report(tmp_path) == 3
    text = capsys.readouterr().out
    assert "dry_run_nav=1" in text and "nav_timeout=1" in text and "nav_detector_unavailable=1" in text
    rows = {parts[0]: parts[1:] for line in text.splitlines() if (parts := line.split())}
    for stage in app.config.TIMING_PIPELINE_STAGES:
        assert stage not in rows
    assert rows["raw_write"] == ["1", "0.500000", "0.500000"]
    assert rows["total"] == ["3", "1.000000", "1.000000"]


# ---------- T48: P0/P1/P2 main & app_config regression tests ----------


def test_loop_stops_when_consecutive_skips_hit_max_skips(tmp_path, monkeypatch, capsys):
    assert app.config.MAX_SKIPS == 30
    monkeypatch.setattr(app.config, "MAX_SKIPS", 3)
    monkeypatch.setattr(app.config, "LOOP_DELAY_S", 0)

    low_loot = sample_base()
    low_loot.loot = Loot()
    device, executor = ReplayDevice(), FakeExecutor()
    pipeline = app.Pipeline(device, FakeVision(low_loot), FakeStrategy(), executor)
    monkeypatch.setattr(app, "build_pipeline", Mock(return_value=pipeline))

    rc = app.main(["--loop", "--debug-out", str(tmp_path)], max_cycles=10)
    assert rc == 1
    assert "Batas skip berturut-turut tercapai (3/3)" in capsys.readouterr().out
    summaries = [json.loads(p.read_text()) for p in tmp_path.glob("cycle_*.json")]
    assert [s["status"] for s in summaries] == ["skipped", "skipped", "skipped"]


def test_loop_resets_consecutive_skips_after_completed_attack(tmp_path, monkeypatch):
    monkeypatch.setattr(app.config, "MAX_SKIPS", 2)
    monkeypatch.setattr(app.config, "LOOP_DELAY_S", 0)

    skip = sample_base()
    skip.loot = Loot()
    good = big_loot_base()
    # skip (1) -> completed (reset to 0) -> skip (1) -> completed (reset to 0): never hits MAX_SKIPS=2!
    bases = [skip, good, skip, good]
    device, executor = ReplayDevice(), FakeExecutor()
    pipeline = app.Pipeline(device, FakeVision(bases), FakeStrategy(), executor)
    monkeypatch.setattr(app, "build_pipeline", Mock(return_value=pipeline))

    rc = app.main(["--loop", "--debug-out", str(tmp_path)], max_cycles=4)
    assert rc == 0
    assert len(executor.executed) == 2


def test_live_zoom_out_recovers_after_transient_runtime_error(tmp_path, caplog):
    device, executor = ReplayDevice(), FakeExecutor()
    device.zoom_out = Mock(side_effect=[RuntimeError("u2 stale"), None])
    vision = FakeVision([sample_base(zoom_ok=False), sample_base()])
    with caplog.at_level(logging.WARNING):
        result = app.run_once(
            device, vision, FakeStrategy(), executor,
            dry_run=False, debug_out=tmp_path, result_detector=live_detector(),
        )
    assert result.status == "completed"
    assert device.zoom_out.call_count == 2
    # 1 initial + 1 post-zoom + 1 wait_for_result poll (no wasted screenshot on failed zoom_out #1).
    assert device.screenshot_calls == 3
    assert len(vision.analyzed) == 2
    summary = json.loads(result.summary_path.read_text())
    assert summary["zoom_out_attempts"] == 2


def test_auto_nav_timeout_saves_raw_frame_evidence(tmp_path):
    unknown_frame = _fixture_frame()
    device = FakeDevice(frames=[unknown_frame])
    screen_detector = ScriptedScreenDetector({id(unknown_frame): "unknown"})
    vision = FakeVision(sample_base(), army=[])

    result = app.run_once(
        device, vision, FakeStrategy(), FakeExecutor(),
        dry_run=False, debug_out=tmp_path,
        result_detector=live_detector(),
        auto_nav=True, screen_detector=screen_detector,
        clock=FakeClock(), sleep=lambda _: None,
    )
    assert result.status == "nav_timeout"
    assert result.exit_code == 1
    summary = json.loads(result.summary_path.read_text())
    assert summary["raw_screenshot"] is not None
    raw_file = app.Path(summary["raw_screenshot"])
    assert raw_file.is_file()
    meta = json.loads(raw_file.with_name(raw_file.stem + "_meta.json").read_text())
    assert meta["status"] == "nav_timeout"


@pytest.mark.parametrize("interrupt_in", ["execute", "return_home"])
def test_keyboard_interrupt_writes_clean_interrupted_summary_and_transitions_home(
    interrupt_in, tmp_path, monkeypatch
):
    base_frame = _fixture_frame()
    scouting = base_frame.copy()
    result_wait = base_frame.copy()
    device = FakeDevice(frames=[scouting, result_wait, result_wait])
    executor = FakeExecutor()
    if interrupt_in == "execute":
        executor.execute = Mock(side_effect=KeyboardInterrupt())
    else:
        monkeypatch.setattr(app, "tap_return_home", Mock(side_effect=KeyboardInterrupt()))

    with pytest.raises(KeyboardInterrupt):
        app.run_once(
            device, FakeVision(), strategy(), executor,
            dry_run=False, debug_out=tmp_path,
            result_detector=ScriptedResultDetector({id(result_wait)}),
            auto_nav=True,
            screen_detector=ScriptedScreenDetector({id(scouting): "scouting"}),
            clock=FakeClock(), sleep=lambda _: None,
        )

    summary_path = next(tmp_path.glob("cycle_*.json"))
    summary = json.loads(summary_path.read_text())
    assert summary["status"] == "interrupted"
    assert summary["error"] == "KeyboardInterrupt"
    assert summary["state"] == "HOME"
    assert summary["state_history"][-1] == "HOME"
    raw_path = app.Path(summary["raw_screenshot"])
    meta = json.loads(raw_path.with_name(raw_path.stem + "_meta.json").read_text())
    assert meta["status"] == "interrupted"


def test_exception_in_result_state_transitions_machine_to_home(tmp_path, monkeypatch):
    base_frame = _fixture_frame()
    scouting = base_frame.copy()
    result_wait = base_frame.copy()
    device = FakeDevice(frames=[scouting, result_wait])
    monkeypatch.setattr(app, "tap_return_home", Mock(side_effect=RuntimeError("nav crash")))

    with pytest.raises(RuntimeError, match="nav crash"):
        app.run_once(
            device, FakeVision(), strategy(), FakeExecutor(),
            dry_run=False, debug_out=tmp_path,
            result_detector=ScriptedResultDetector({id(result_wait)}),
            auto_nav=True,
            screen_detector=ScriptedScreenDetector({id(scouting): "scouting"}),
            clock=FakeClock(), sleep=lambda _: None,
        )

    summary = json.loads(next(tmp_path.glob("cycle_*.json")).read_text())
    assert summary["status"] == "error"
    assert summary["state"] == "HOME"
    assert summary["state_history"] == ["SCOUTING", "ATTACKING", "RESULT", "HOME"]


def test_time_to_first_action_excludes_auto_nav_duration(tmp_path, monkeypatch):
    perf_now = 10.0

    def fake_perf_counter():
        return perf_now

    monkeypatch.setattr(app.time, "perf_counter", fake_perf_counter)
    scouting = _fixture_frame()

    def slow_nav(*args, **kwargs):
        nonlocal perf_now
        perf_now += 12.5  # 12.5s spent navigating menus & clouds
        return app.navigate_to_scouting.__wrapped__(*args, **kwargs) if hasattr(app.navigate_to_scouting, "__wrapped__") else (
            type("Nav", (), {"taps": 2, "last_state": "scouting", "status": "scouting"})(),
            scouting,
        )

    monkeypatch.setattr(app, "navigate_to_scouting", slow_nav)

    orig_plan = FakeStrategy.plan_attack

    class TimedStrategy(FakeStrategy):
        def plan_attack(self, base, army):
            nonlocal perf_now
            perf_now += 0.25
            return super().plan_attack(base, army)

    del orig_plan
    result = app.run_once(
        FakeDevice(frames=[scouting]), FakeVision(), TimedStrategy(), FakeExecutor(),
        dry_run=True, debug_out=tmp_path,
        auto_nav=True, screen_detector=Mock(available=True),
    )
    summary = json.loads(result.summary_path.read_text())
    assert summary["timing"]["time_to_first_action"] == pytest.approx(0.25)
    assert summary["timing"]["total"] >= 12.75


def test_live_wait_for_result_records_wait_duration_and_meta_error_does_not_abort_summary(
    tmp_path, monkeypatch
):
    base_frame = _fixture_frame()
    scouting = base_frame.copy()
    fighting = base_frame.copy()
    result_frame = base_frame.copy()
    device = FakeDevice(frames=[scouting, fighting, fighting, result_frame])
    clock = FakeClock()

    orig_write_text = app.Path.write_text

    def flaky_write_text(self, data, *args, **kwargs):
        if self.name.endswith("_meta.json"):
            raise OSError("disk full on meta")
        return orig_write_text(self, data, *args, **kwargs)

    monkeypatch.setattr(app.Path, "write_text", flaky_write_text)

    result = app.run_once(
        device, FakeVision(), strategy(), FakeExecutor(),
        dry_run=False, debug_out=tmp_path,
        result_detector=ScriptedResultDetector({id(result_frame)}),
        clock=clock, sleep=clock.sleep,
    )
    assert result.status == "completed"
    summary = json.loads(result.summary_path.read_text())
    assert summary["wait_duration_s"] == pytest.approx(2.0)
    assert "disk full on meta" in summary["raw_error"]


def test_timing_report_excludes_interrupted_and_error_pipeline_stages(tmp_path, capsys):
    zeros = dict.fromkeys(app.config.TIMING_STAGES, 0.0)
    for status in ("interrupted", "error"):
        payload = {
            "status": status,
            "timing_version": app.config.TIMING_VERSION,
            "timing": {**zeros, "raw_write": 0.2, "total": 1.5},
        }
        (tmp_path / f"cycle_{status}.json").write_text(json.dumps(payload))
    assert app.timing_report(tmp_path) == 2
    text = capsys.readouterr().out
    assert "interrupted=1" in text and "error=1" in text
    rows = {parts[0]: parts[1:] for line in text.splitlines() if (parts := line.split())}
    for stage in app.config.TIMING_PIPELINE_STAGES:
        assert stage not in rows
    assert rows["total"] == ["2", "1.500000", "1.500000"]


# ---------- T59: banner notifikasi Android & zoom fail-fast (Home Village) ----------

def _banner_once(monkeypatch, box):
    from builder_base import notification_guard as ng

    calls = {"n": 0}

    def detect(frame, profile=None):
        calls["n"] += 1
        return box if calls["n"] == 1 else None

    monkeypatch.setattr(ng, "detect_heads_up_banner", detect)
    return ng


def test_hv_no_banner_summary_fields(tmp_path):
    device = ReplayDevice()
    result = app.run_once(device, FakeVision(), FakeStrategy(), FakeExecutor(), debug_out=tmp_path)
    summary = json.loads(result.summary_path.read_text())
    assert summary["banner_detected"] is False and summary["banner_cleared"] is False
    assert summary["notification_banner"] is None
    assert device.swipes == []


def test_hv_dry_run_banner_only_warns(tmp_path, monkeypatch, caplog):
    from core.contracts import BBox

    ng = _banner_once(monkeypatch, BBox(140, 95, 2230, 310))
    device = ReplayDevice()
    with caplog.at_level(logging.WARNING):
        result = app.run_once(device, FakeVision(), FakeStrategy(), FakeExecutor(), debug_out=tmp_path)
    assert result.status == "completed"
    assert device.swipes == [] and device.taps == []
    assert device.screenshot_calls == 1
    assert ng.DRY_RUN_MESSAGE in caplog.text
    summary = json.loads(result.summary_path.read_text())
    assert summary["banner_detected"] is True and summary["banner_cleared"] is False


def test_hv_live_banner_swiped_before_analysis(tmp_path, monkeypatch):
    from core.contracts import BBox

    box = BBox(140, 95, 2230, 310)
    ng = _banner_once(monkeypatch, box)
    device, executor = ReplayDevice(), FakeExecutor()
    vision = FakeVision()
    sleeps = []
    result = app.run_once(device, vision, FakeStrategy(), executor, dry_run=False,
                          debug_out=tmp_path, result_detector=live_detector(),
                          sleep=sleeps.append, clock=lambda: 0.0)
    assert result.status == "completed"
    cx, cy, _, ey = ng.swipe_dismiss_points(box)
    assert device.swipes == [((cx, cy), (cx, ey), ng.BANNER_SWIPE_DURATION_MS)]
    assert sleeps[0] == ng.BANNER_SETTLE_S
    # 1 awal + 1 setelah swipe-dismiss + 1 poll layar hasil.
    assert device.screenshot_calls == 3
    assert len(vision.analyzed) == 1
    summary = json.loads(result.summary_path.read_text())
    assert summary["banner_detected"] is True and summary["banner_cleared"] is True
    assert summary["notification_banner"]["attempts"] == 1


def test_hv_zoom_out_unavailable_is_fail_fast(tmp_path, capsys):
    from device.adb import ZoomOutUnavailableError

    device, executor = ReplayDevice(), FakeExecutor()
    device.zoom_out = Mock(side_effect=ZoomOutUnavailableError("Koneksi uiautomator2 gagal"))
    sleeps = []
    result = app.run_once(device, FakeVision(sample_base(zoom_ok=False)), FakeStrategy(), executor,
                          dry_run=False, debug_out=tmp_path, result_detector=live_detector(),
                          sleep=sleeps.append)
    assert result.status == "zoom_required"
    assert device.zoom_out.call_count == 1 and sleeps == []
    assert "Silakan zoom out manual di game sebelum analisis ulang." in capsys.readouterr().out
    assert json.loads(result.summary_path.read_text())["zoom_out_attempts"] == 1


def test_hv_zoom_out_transient_error_settles_between_attempts(tmp_path):
    from device.config import ZOOM_OUT_RETRY_SETTLE_S

    device, executor = ReplayDevice(), FakeExecutor()
    device.zoom_out = Mock(side_effect=RuntimeError("Gesture pinch-in gagal"))
    sleeps = []
    result = app.run_once(device, FakeVision(sample_base(zoom_ok=False)), FakeStrategy(), executor,
                          dry_run=False, debug_out=tmp_path, result_detector=live_detector(),
                          sleep=sleeps.append)
    assert result.status == "zoom_required"
    assert device.zoom_out.call_count == app.config.MAX_ZOOM_OUT_RETRIES == 2
    assert sleeps == [ZOOM_OUT_RETRY_SETTLE_S]
