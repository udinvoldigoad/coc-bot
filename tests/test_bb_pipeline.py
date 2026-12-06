"""End-to-end Builder Base pipeline (builder_base/pipeline.py) & CLI --mode builder.

Semua test memakai FakeDevice / fixture asli; tidak ada tap ke HP sungguhan.
"""

from __future__ import annotations

from dataclasses import replace
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import main as app
from builder_base import pipeline as bbp
from builder_base.executor import BBExecutor
from builder_base.screen_state import BBScreenObservation, BBScreenStateDetector
from builder_base.strategy import BBStrategy
from builder_base.vision import BBVision
from core.contracts import ArmySlot
from core.fakes import FakeDevice, sample_base

FIXTURE = Path(__file__).parent / "fixtures" / "bases" / "base_001.png"


@pytest.fixture(scope="module")
def hv_frame():
    """Fixture asli Home Village (`base_001.png`) yang memuat kartu spell."""
    image = cv2.imread(str(FIXTURE))
    assert image is not None, FIXTURE
    return image


@pytest.fixture(scope="module")
def frame(hv_frame):
    """Salinan in-memory `base_001.png` tanpa 3 kartu spell HV (hanya troop + hero)."""
    image = hv_frame.copy()
    image[896:1075, 1135:1565] = hv_frame[896:1075, 1565:1995]
    return image


@pytest.fixture(scope="module")
def real_vision():
    return BBVision()


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(0.0, seconds)


class ScriptedDetector:
    """Mock detektor BB: state ditentukan per panggilan classify (tanpa template palsu)."""

    def __init__(
        self,
        states,
        *,
        available=True,
        result_available=True,
        stage2_available=None,
        action_pos=(1200, 900),
    ):
        self.states = list(states)
        self.available = available
        self.result_available = result_available
        if stage2_available is not None:
            self.stage2_available = stage2_available
        self.action_pos = action_pos
        self.calls = []

    def _next(self):
        return self.states.pop(0) if len(self.states) > 1 else self.states[0]

    def classify(self, img, *, scouting_army_fn=None):
        state = self._next()
        self.calls.append(state)
        pos = self.action_pos if state in ("bb_home", "bb_attack_menu", "bb_result") else None
        return BBScreenObservation(state=state, confidence=1.0, action_pos=pos,
                                   stage={"bb_scouting": 1, "bb_stage_2_scouting": 2}.get(state))

    def is_result_screen(self, img):
        return self.classify(img).state == "bb_result"


def offline_strategy(**kw):
    return BBStrategy(use_llm=False, **kw)


def summary_of(result):
    return json.loads(Path(result.summary_path).read_text(encoding="utf-8"))


def device_calls(device):
    return [c.name for c in device.calls]


def run(device, vision, tmp_path, *, clock=None, strategy=None, executor=None, **kw):
    clock = clock or FakeClock()
    return bbp.run_bb_once(
        device, vision, strategy or offline_strategy(),
        executor or BBExecutor(debug_out=tmp_path, early_stop_poll_s=1.0),
        debug_out=tmp_path, clock=clock, sleep=clock.sleep, **kw,
    )


# ---------- Dry-run E2E dengan komponen BB asli ----------

def test_dry_run_stage_1_end_to_end_on_real_fixture(frame, real_vision, tmp_path):
    device = FakeDevice([frame])
    result = run(device, real_vision, tmp_path)
    assert (result.status, result.exit_code, result.stages_played) == ("completed", 0, 1)
    assert not device.taps and device.zoom_outs == 0
    assert result.stage_1_plan and result.stage_1_plan.actions
    assert (tmp_path / "bb_stage1_overlay.png").is_file()
    assert list((tmp_path / "raw").glob("bb_raw_*_stage_1.png"))
    data = summary_of(result)
    assert data["mode"] == "builder" and data["run_mode"] == "dry-run" and data["dry_run"] is True
    assert data["state_history"] == ["STAGE_1_SCOUTING", "STAGE_1_ATTACKING", "BB_HOME"]
    assert data["stage_1_action_count"] == len(result.stage_1_plan.actions)
    assert data["stage_2_action_count"] == 0
    assert data["fallback_reasons"] and data["fallback_reasons"][0]
    for key in ("timestamp", "status", "stages_played", "max_stage", "effective_max_stage",
                "fast_deploy", "state", "state_events", "timing", "stage_1_actions",
                "stage_2_actions", "zoom_out_attempts", "auto_nav", "nav_taps", "nav_last_state",
                "capture_screenshots", "repairs", "error"):
        assert key in data


def test_home_village_frame_rejected_as_not_scouting(hv_frame, real_vision, tmp_path):
    device = FakeDevice([hv_frame])
    result = run(device, real_vision, tmp_path)
    assert (result.status, result.exit_code, result.stages_played) == ("not_scouting", 1, 0)
    assert not device.taps
    assert "Layar tampak seperti Home Village (kartu spell/CC), bukan Builder Base" in real_vision.diagnostics


def test_dry_run_fast_deploy_is_recorded_and_forwarded(frame, real_vision, tmp_path):
    strategy = offline_strategy()
    strategy.context = replace(strategy.context, fast_deploy=True)
    result = run(FakeDevice([frame]), real_vision, tmp_path, strategy=strategy, fast_deploy=True)
    assert result.status == "completed"
    assert summary_of(result)["fast_deploy"] is True


def test_dry_run_with_mock_llm_uses_llm_plan(frame, real_vision, tmp_path):
    llm = Mock(side_effect=RuntimeError("down"))
    strategy = BBStrategy(llm=llm, total_timeout_s=2)
    result = run(FakeDevice([frame]), real_vision, tmp_path, strategy=strategy)
    assert result.status == "completed" and result.stage_1_plan.actions
    assert "request LLM gagal" in summary_of(result)["fallback_reasons"][0]


# ---------- Live E2E (mock detector, FakeDevice) ----------

def test_live_one_stage_end_to_end(frame, real_vision, tmp_path):
    device = FakeDevice([frame])
    detector = ScriptedDetector(["bb_scouting", "bb_result"])
    # Stage 1 should_stop polls see bb_scouting until the plan runs; afterwards the result.
    detector.states = ["bb_scouting"] * 200 + ["bb_result"]
    result = run(device, real_vision, tmp_path, dry_run=False, screen_detector=detector, max_stage=1)
    assert (result.status, result.exit_code, result.stages_played) == ("completed", 0, 1)
    assert device.taps  # serangan Stage 1 dikirim ke FakeDevice
    data = summary_of(result)
    assert data["run_mode"] == "live"
    assert data["state_history"] == ["STAGE_1_SCOUTING", "STAGE_1_ATTACKING", "BB_RESULT", "BB_HOME"]
    assert data["nav_taps"] == 0


def test_live_two_stage_full_end_to_end_with_auto_nav(frame, real_vision, tmp_path):
    device = FakeDevice([frame])
    states = (["bb_home", "bb_attack_menu", "unknown"]          # navigasi -> scouting
              + ["bb_scouting"] * 2                              # should_stop Stage 1 (lanjut)
              + ["bb_stage_2_scouting"]                          # should_stop: berhenti awal
              + ["bb_stage_2_scouting"]                          # wait_stage_outcome -> stage_2
              + ["bb_stage_2_scouting"] * 3                      # should_stop Stage 2 (lanjut)
              + ["bb_result"] * 2                                 # stop + hasil akhir
              + ["bb_result", "bb_home"])                        # Return Home + home
    detector = ScriptedDetector(states)
    result = run(device, real_vision, tmp_path, dry_run=False, auto_nav=True, screen_detector=detector)
    assert (result.status, result.exit_code, result.stages_played) == ("completed", 0, 2)
    assert result.stage_2_plan and result.stage_2_plan.actions
    assert (tmp_path / "bb_stage1_overlay.png").is_file()
    assert (tmp_path / "bb_stage2_overlay.png").is_file()
    assert len(list((tmp_path / "raw").glob("bb_raw_*_stage_*.png"))) == 2
    data = summary_of(result)
    assert data["state_history"] == [
        "BB_HOME", "BB_MATCHING", "STAGE_1_SCOUTING", "STAGE_1_ATTACKING", "STAGE_2_TRANSITION",
        "STAGE_2_SCOUTING", "STAGE_2_ATTACKING", "BB_RESULT", "BB_HOME",
    ]
    assert data["nav_taps"] == 3  # home + attack menu + Return Home
    assert data["nav_last_state"] == "bb_home"
    assert data["stage_2_action_count"] > 0
    assert device.taps.count((1200, 900)) == 3


def test_stage_1_should_stop_prevents_late_ability_taps(frame, real_vision, tmp_path):
    device = FakeDevice([frame])
    detector = ScriptedDetector(["bb_result"])
    result = run(device, real_vision, tmp_path, dry_run=False, screen_detector=detector, max_stage=1)
    assert result.status == "completed"
    full = BBExecutor(debug_out=tmp_path / "full")
    clock = FakeClock()
    plan = result.stage_1_plan
    army = real_vision.detect_army(frame)
    reference = FakeDevice([frame])
    full.execute(plan, army, reference, dry_run=False, stage=1, frame=frame, clock=clock, sleep=clock.sleep)
    assert len(device.taps) < len(reference.taps)


def test_live_timeout_goes_home_safely(frame, real_vision, tmp_path):
    detector = ScriptedDetector(["bb_scouting"])
    result = run(FakeDevice([frame]), real_vision, tmp_path, dry_run=False, screen_detector=detector)
    assert (result.status, result.exit_code) == ("timeout", 1)
    data = summary_of(result)
    assert data["status"] == "timeout"
    assert data["state"] == "BB_HOME"


def test_live_stage2_unavailable_downgrades_effective_max_stage(frame, real_vision, tmp_path, caplog):
    device = FakeDevice([frame])
    detector = ScriptedDetector(
        ["bb_scouting"] * 200 + ["bb_stage_2_scouting", "bb_result"],
        result_available=True,
        stage2_available=False,
    )
    with caplog.at_level(logging.WARNING, logger="builder_base.pipeline"):
        result = run(
            device, real_vision, tmp_path, dry_run=False, screen_detector=detector, max_stage=2
        )
    assert (result.status, result.exit_code, result.stages_played) == ("completed", 0, 1)
    data = summary_of(result)
    assert data["max_stage"] == 2
    assert data["effective_max_stage"] == 1
    assert "effective_max_stage diturunkan" in caplog.text


def test_live_should_stop_transient_adb_error_does_not_crash_cycle(frame, real_vision, tmp_path):
    base_dev = FakeDevice([frame])
    orig_screenshot = base_dev.screenshot
    calls = 0

    def glitchy_screenshot():
        nonlocal calls
        calls += 1
        # Glitch tunggal saat should_stop_fn polling di tengah Stage 1.
        if calls == 2:
            raise RuntimeError("transient adb disconnect")
        return orig_screenshot()

    base_dev.screenshot = glitchy_screenshot  # type: ignore[method-assign]
    detector = ScriptedDetector(["bb_scouting"] * 200 + ["bb_result"])
    result = run(base_dev, real_vision, tmp_path, dry_run=False, screen_detector=detector, max_stage=1)
    assert (result.status, result.exit_code, result.stages_played) == ("completed", 0, 1)


def test_live_portrait_while_waiting(frame, real_vision, tmp_path):
    portrait = np.zeros((2400, 1080, 3), dtype=np.uint8)
    vision = Mock(analyze_base=real_vision.analyze_base, detect_army=real_vision.detect_army)
    strategy = offline_strategy()
    device = FakeDevice([frame])
    executor = Mock()
    executor.execute.side_effect = lambda *a, **k: setattr(device, "_frames", [portrait])
    detector = ScriptedDetector(["bb_scouting"])
    clock = FakeClock()
    result = bbp.run_bb_once(device, vision, strategy, executor, dry_run=False, debug_out=tmp_path,
                             screen_detector=detector, clock=clock, sleep=clock.sleep)
    assert (result.status, result.exit_code) == ("portrait", 1)


# ---------- Early stops ----------

def test_portrait_stops_before_vision(tmp_path, capsys):
    device = FakeDevice([np.zeros((2400, 1080, 3), dtype=np.uint8)])
    vision = Mock()
    result = run(device, vision, tmp_path)
    assert (result.status, result.exit_code) == ("portrait", 1)
    assert "Buka Clash of Clans dulu" in capsys.readouterr().out
    vision.analyze_base.assert_not_called()
    assert not device.taps


def zoomed_vision(frame, real_vision, zoom_ok=False):
    base = replace(real_vision.analyze_base(frame), zoom_ok=zoom_ok)
    return Mock(analyze_base=Mock(return_value=base), detect_army=real_vision.detect_army)


def test_zoom_required_dry_run_sends_no_gesture(frame, real_vision, tmp_path, capsys):
    device = FakeDevice([frame])
    result = run(device, zoomed_vision(frame, real_vision), tmp_path)
    assert (result.status, result.exit_code) == ("zoom_required", 1)
    assert device.zoom_outs == 0 and not device.taps
    assert summary_of(result)["zoom_out_attempts"] == 0
    assert "zoom out manual" in capsys.readouterr().out


def test_zoom_required_live_retries_twice(frame, real_vision, tmp_path):
    device = FakeDevice([frame])
    detector = ScriptedDetector(["bb_scouting"])
    vision = zoomed_vision(frame, real_vision)
    result = run(device, vision, tmp_path, dry_run=False, screen_detector=detector)
    assert (result.status, result.exit_code) == ("zoom_required", 1)
    assert device.zoom_outs == bbp.MAX_ZOOM_OUT_RETRIES == 2
    assert vision.analyze_base.call_count == 3
    assert not device.taps
    assert summary_of(result)["zoom_out_attempts"] == 2


def test_zoom_out_success_continues_live(frame, real_vision, tmp_path):
    good = real_vision.analyze_base(frame)
    vision = Mock(analyze_base=Mock(side_effect=[replace(good, zoom_ok=False), good]),
                  detect_army=real_vision.detect_army)
    device = FakeDevice([frame])
    detector = ScriptedDetector(["bb_scouting"] * 200 + ["bb_result"])
    result = run(device, vision, tmp_path, dry_run=False, screen_detector=detector, max_stage=1)
    assert result.status == "completed" and device.zoom_outs == 1


def test_zoom_out_retries_on_runtime_error_and_breaks_on_not_implemented(frame, real_vision, tmp_path):
    # 1) RuntimeError pada percobaan ke-1 tetap mencoba percobaan ke-2 (uiautomator2 reconnect).
    good = real_vision.analyze_base(frame)
    vision = Mock(
        analyze_base=Mock(side_effect=[replace(good, zoom_ok=False), good]),
        detect_army=real_vision.detect_army,
    )
    device = FakeDevice([frame])
    zoom_calls = 0

    def flaky_zoom():
        nonlocal zoom_calls
        zoom_calls += 1
        if zoom_calls == 1:
            raise RuntimeError("uiautomator2 stale session")

    device.zoom_out = flaky_zoom  # type: ignore[method-assign]
    detector = ScriptedDetector(["bb_scouting"] * 200 + ["bb_result"])
    result = run(device, vision, tmp_path / "rt", dry_run=False, screen_detector=detector, max_stage=1)
    assert result.status == "completed"
    assert zoom_calls == 2
    assert summary_of(result)["zoom_out_attempts"] == 2

    # 2) NotImplementedError langsung break tanpa retry ke-2.
    vision2 = zoomed_vision(frame, real_vision, zoom_ok=False)
    device2 = FakeDevice([frame])
    ni_calls = 0

    def unsupported_zoom():
        nonlocal ni_calls
        ni_calls += 1
        raise NotImplementedError("zoom_out not supported")

    device2.zoom_out = unsupported_zoom  # type: ignore[method-assign]
    result2 = run(
        device2, vision2, tmp_path / "ni", dry_run=False, screen_detector=ScriptedDetector(["bb_scouting"])
    )
    assert (result2.status, result2.exit_code) == ("zoom_required", 1)
    assert ni_calls == 1
    assert summary_of(result2)["zoom_out_attempts"] == 1


@pytest.mark.parametrize("dry_run", [True, False])
def test_not_scouting_sends_no_tap(frame, real_vision, tmp_path, capsys, dry_run):
    army = [replace(s, ready=False) for s in real_vision.detect_army(frame)]
    vision = Mock(analyze_base=real_vision.analyze_base, detect_army=Mock(return_value=army))
    device = FakeDevice([frame])
    strategy = Mock()
    result = run(device, vision, tmp_path, strategy=strategy, dry_run=dry_run,
                 screen_detector=ScriptedDetector(["bb_scouting"]))
    assert (result.status, result.exit_code) == ("not_scouting", 1)
    assert bbp.BB_NOT_SCOUTING_MESSAGE in capsys.readouterr().out
    assert not device.taps
    strategy.plan_stage.assert_not_called()


@pytest.mark.parametrize("detector", [
    ScriptedDetector(["bb_result"], available=False, result_available=False),
    SimpleNamespace(available=False),  # mock tanpa result_available -> fallback ke available
])
def test_detector_unavailable_touches_no_device(tmp_path, capsys, detector):
    device = Mock()
    result = run(device, Mock(), tmp_path, dry_run=False, screen_detector=detector)
    assert (result.status, result.exit_code) == ("detector_unavailable", 1)
    assert device.mock_calls == []
    assert bbp.BB_LIVE_DETECTOR_REQUIRED in capsys.readouterr().out
    assert summary_of(result)["status"] == "detector_unavailable"


def test_default_detector_is_calibrated_and_empty_dir_blocks_live(tmp_path):
    default_det = BBScreenStateDetector()
    assert default_det.available is True
    assert default_det.nav_available is True
    assert default_det.result_available is True
    assert default_det.stage2_available is True

    empty_det = BBScreenStateDetector(ui_template_dir=tmp_path / "empty_ui")
    device = Mock()
    result = run(device, Mock(), tmp_path, dry_run=False, screen_detector=empty_det)
    assert result.status == "detector_unavailable" and device.mock_calls == []


@pytest.mark.parametrize("dry_run", [True, False])
def test_nav_detector_unavailable_touches_no_device(tmp_path, capsys, dry_run):
    device = Mock()
    detector = ScriptedDetector(["bb_home"], available=False, result_available=True)
    result = run(device, Mock(), tmp_path, dry_run=dry_run, auto_nav=True, screen_detector=detector)
    assert (result.status, result.exit_code) == ("nav_detector_unavailable", 1)
    assert device.mock_calls == []
    assert bbp.BB_NAV_DETECTOR_REQUIRED in capsys.readouterr().out


def test_dry_run_nav_sends_no_tap(frame, tmp_path):
    device = FakeDevice([frame])
    detector = ScriptedDetector(["bb_home"])
    result = run(device, Mock(), tmp_path, auto_nav=True, screen_detector=detector)
    assert (result.status, result.exit_code) == ("dry_run_nav", 0)
    assert not device.taps
    assert list((tmp_path / "raw").glob("bb_raw_*_stage_1.png"))


def test_nav_timeout_maps_status(frame, tmp_path):
    device = FakeDevice([frame])
    detector = ScriptedDetector(["unknown"])
    vision = Mock(detect_army=Mock(return_value=[]))
    result = run(device, vision, tmp_path, dry_run=False, auto_nav=True, screen_detector=detector)
    assert (result.status, result.exit_code) == ("nav_timeout", 1)
    assert not device.taps


def test_nav_portrait(tmp_path, capsys):
    device = FakeDevice([np.zeros((2400, 1080, 3), dtype=np.uint8)])
    result = run(device, Mock(), tmp_path, auto_nav=True, screen_detector=ScriptedDetector(["bb_home"]))
    assert (result.status, result.exit_code) == ("portrait", 1)
    assert "Buka Clash of Clans dulu" in capsys.readouterr().out


@pytest.mark.parametrize("kwargs", [
    {"live_capture": True},
    {"live_capture": True, "dry_run": False, "auto_nav": True},
    {"max_stage": 3},
])
def test_invalid_arguments(tmp_path, kwargs):
    with pytest.raises(ValueError):
        run(FakeDevice(), Mock(), tmp_path, **kwargs)


def test_error_still_writes_summary(frame, tmp_path):
    vision = Mock(analyze_base=Mock(side_effect=RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        run(FakeDevice([frame]), vision, tmp_path)
    (path,) = tmp_path.glob("bb_cycle_*.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["error"] == "RuntimeError: boom" and data["status"] == "error"


def test_keyboard_interrupt_writes_clean_summary_and_aborts_home(frame, real_vision, tmp_path, monkeypatch):
    # 1) Interupsi saat STAGE_1_ATTACKING -> summary status="interrupted", state="BB_HOME".
    executor = Mock()
    executor.execute.side_effect = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        run(FakeDevice([frame]), real_vision, tmp_path / "atk", executor=executor)
    (path1,) = (tmp_path / "atk").glob("bb_cycle_*.json")
    data1 = json.loads(path1.read_text(encoding="utf-8"))
    assert data1["status"] == "interrupted"
    assert data1["error"] == "KeyboardInterrupt"
    assert data1["state"] == "BB_HOME"
    assert data1["state_history"][-2:] == ["STAGE_1_ATTACKING", "BB_HOME"]

    # 2) Interupsi saat BB_RESULT (di dalam bb_tap_return_home) -> aman transisi ke BB_HOME.
    monkeypatch.setattr(bbp, "bb_tap_return_home", Mock(side_effect=KeyboardInterrupt()))
    detector = ScriptedDetector(["unknown"] + ["bb_scouting"] * 200 + ["bb_result"])
    with pytest.raises(KeyboardInterrupt):
        run(
            FakeDevice([frame]),
            real_vision,
            tmp_path / "res",
            dry_run=False,
            auto_nav=True,
            screen_detector=detector,
            max_stage=1,
        )
    (path2,) = (tmp_path / "res").glob("bb_cycle_*.json")
    data2 = json.loads(path2.read_text(encoding="utf-8"))
    assert data2["status"] == "interrupted"
    assert data2["error"] == "KeyboardInterrupt"
    assert data2["state"] == "BB_HOME"
    assert data2["state_history"][-2:] == ["BB_RESULT", "BB_HOME"]


# ---------- Live capture ----------

def test_live_capture_saves_result_without_return_home_tap(frame, real_vision, tmp_path):
    device = FakeDevice([frame])
    capture_dir = tmp_path / "captures"
    clock = FakeClock()
    result = run(device, real_vision, tmp_path, clock=clock, dry_run=False, live_capture=True,
                 capture_dir=capture_dir, capture_wait_s=120.0)
    assert (result.status, result.exit_code) == ("completed", 0)
    saved = list(capture_dir.glob("bb_result_*.png"))
    assert len(saved) == 1
    assert clock.now >= 120.0
    data = summary_of(result)
    assert data["run_mode"] == "live-capture"
    assert data["capture_screenshots"] == [str(saved[0].resolve())]
    assert data["state_history"][-1] == "BB_HOME" and "BB_RESULT" not in data["state_history"]
    assert data["nav_taps"] == 0
    # Tap hanya dari serangan Stage 1: tidak ada tap setelah screenshot hasil.
    assert device_calls(device)[-1] == "screenshot"


# ---------- build_bb_pipeline ----------

@pytest.mark.parametrize("missing", [False, True])
def test_build_bb_pipeline_creates_client_once(tmp_path, monkeypatch, missing):
    import strategy.llm as llm_module
    fake_llm = Mock(return_value="not json")
    factory = Mock(side_effect=RuntimeError("env belum diisi")) if missing else Mock(return_value=fake_llm)
    monkeypatch.setattr(llm_module, "make_openai_llm", factory)
    monkeypatch.setattr(llm_module, "resolve_timeout", lambda: 3)
    args = app.make_parser().parse_args(["--mode", "builder", "--serial", "example", "--bb-fast-deploy",
                                         "--debug-out", str(tmp_path)])
    pipeline = bbp.build_bb_pipeline(args)
    assert pipeline.device.serial == "example"
    assert isinstance(pipeline.vision, BBVision) and isinstance(pipeline.executor, BBExecutor)
    assert pipeline.strategy.context.fast_deploy is True
    army = [ArmySlot("barbarian", "troop", 5, (500, 980), True)]
    for _ in range(2):
        plan = pipeline.strategy.plan_stage(sample_base(), army, stage=1)
        assert plan.actions and pipeline.strategy.last_fallback_reason
    factory.assert_called_once_with(3)


# ---------- CLI main(["--mode", "builder", ...]) ----------

@pytest.mark.parametrize("argv, message", [
    (["--bb-fast-deploy"], "hanya untuk --mode builder"),
    (["--bb-max-stage", "1"], "hanya untuk --mode builder"),
    (["--bb-max-stage", "2"], "hanya untuk --mode builder"),
    (["--bb-live-capture", "--live"], "hanya untuk --mode builder"),
    (["--mode", "builder", "--live", "--live-wait-fixed"], "--bb-live-capture"),
    (["--mode", "builder", "--bb-live-capture"], "wajib dipakai bersama --live"),
    (["--mode", "builder", "--live", "--bb-live-capture", "--loop"], "tidak boleh bersama --loop"),
    (["--mode", "builder", "--live", "--bb-live-capture", "--auto-nav"], "tidak boleh bersama --auto-nav"),
    (["--mode", "builder", "--bb-max-stage", "3"], "invalid choice"),
])
def test_cli_rejects_cross_flags(argv, message, capsys):
    with pytest.raises(SystemExit) as exc:
        app.main(argv)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_cli_home_mode_unchanged_by_default(monkeypatch):
    run_once = Mock(return_value=SimpleNamespace(exit_code=0))
    monkeypatch.setattr(app, "build_pipeline", Mock(return_value=Mock()))
    monkeypatch.setattr(app, "run_once", run_once)
    builder = Mock()
    monkeypatch.setattr(bbp, "build_bb_pipeline", builder)
    assert app.main([]) == 0
    run_once.assert_called_once()
    builder.assert_not_called()


def test_cli_live_rejected_with_uncalibrated_detector(monkeypatch, capsys, tmp_path):
    input_fn = Mock(return_value="ya")
    build = Mock()
    monkeypatch.setattr(bbp, "build_bb_pipeline", build)
    empty_factory = lambda: BBScreenStateDetector(ui_template_dir=tmp_path / "empty_ui")
    assert app.main(["--mode", "builder", "--live"], input_fn=input_fn,
                    bb_screen_detector_factory=empty_factory) == 1
    assert bbp.BB_LIVE_DETECTOR_REQUIRED in capsys.readouterr().out
    input_fn.assert_not_called()
    build.assert_not_called()


def test_cli_auto_nav_rejected_with_uncalibrated_detector(monkeypatch, capsys, tmp_path):
    input_fn = Mock(return_value="ya")
    build = Mock()
    monkeypatch.setattr(bbp, "build_bb_pipeline", build)
    empty_factory = lambda: BBScreenStateDetector(ui_template_dir=tmp_path / "empty_ui")
    assert app.main(["--mode", "builder", "--auto-nav"], input_fn=input_fn,
                    bb_screen_detector_factory=empty_factory) == 1
    assert bbp.BB_NAV_DETECTOR_REQUIRED in capsys.readouterr().out
    input_fn.assert_not_called()
    build.assert_not_called()


def test_cli_live_with_default_calibrated_detector_reaches_confirmation(monkeypatch):
    input_fn = Mock(return_value="tidak")
    build = Mock()
    monkeypatch.setattr(bbp, "build_bb_pipeline", build)
    assert app.main(["--mode", "builder", "--live"], input_fn=input_fn) == 1
    input_fn.assert_called_once()
    build.assert_not_called()


@pytest.mark.parametrize("answer, code", [("ya", 0), ("y", 1), ("YA", 1)])
def test_cli_live_requires_exact_confirmation(monkeypatch, answer, code):
    detector = ScriptedDetector(["bb_result"])
    pipeline = bbp.BBPipeline(Mock(), Mock(), Mock(), Mock(), None)
    build = Mock(return_value=pipeline)
    run_bb = Mock(return_value=SimpleNamespace(exit_code=0))
    monkeypatch.setattr(bbp, "build_bb_pipeline", build)
    monkeypatch.setattr(bbp, "run_bb_once", run_bb)
    input_fn = Mock(return_value=answer)
    assert app.main(["--mode", "builder", "--live", "--bb-max-stage", "1", "--bb-fast-deploy"],
                    input_fn=input_fn, bb_screen_detector_factory=lambda: detector) == code
    input_fn.assert_called_once()
    if code:
        build.assert_not_called()
        return
    args = build.call_args.args[0]
    assert args.bb_screen_detector is detector
    kwargs = run_bb.call_args.kwargs
    assert kwargs["dry_run"] is False and kwargs["max_stage"] == 1 and kwargs["fast_deploy"] is True
    assert kwargs["live_capture"] is False


def test_cli_live_capture_skips_result_gate_but_confirms(monkeypatch):
    factory = Mock()
    run_bb = Mock(return_value=SimpleNamespace(exit_code=0))
    monkeypatch.setattr(bbp, "build_bb_pipeline", Mock(return_value=bbp.BBPipeline(*[Mock()] * 4)))
    monkeypatch.setattr(bbp, "run_bb_once", run_bb)
    input_fn = Mock(return_value="ya")
    assert app.main(["--mode", "builder", "--live", "--bb-live-capture"], input_fn=input_fn,
                    bb_screen_detector_factory=factory) == 0
    factory.assert_not_called()
    input_fn.assert_called_once()
    assert run_bb.call_args.kwargs["live_capture"] is True


def test_cli_builder_dry_run_never_prompts(monkeypatch):
    run_bb = Mock(return_value=SimpleNamespace(exit_code=0))
    monkeypatch.setattr(bbp, "build_bb_pipeline", Mock(return_value=bbp.BBPipeline(*[Mock()] * 4)))
    monkeypatch.setattr(bbp, "run_bb_once", run_bb)
    input_fn = Mock()
    assert app.main(["--mode", "builder"], input_fn=input_fn) == 0
    input_fn.assert_not_called()
    assert run_bb.call_args.kwargs["dry_run"] is True
    assert run_bb.call_args.kwargs["max_stage"] == 2


def test_cli_loop_builds_one_llm_client_for_two_cycles(frame, monkeypatch, tmp_path):
    import device as device_module
    import strategy.llm as llm_module
    factory = Mock(side_effect=RuntimeError("env belum diisi"))
    monkeypatch.setattr(llm_module, "make_openai_llm", factory)
    monkeypatch.setattr(llm_module, "resolve_timeout", lambda: 3)
    fake = FakeDevice([frame])
    monkeypatch.setattr(device_module, "ADBDevice", lambda serial=None: fake)
    monkeypatch.setattr(app.config, "LOOP_DELAY_S", 0)
    build = Mock(wraps=bbp.build_bb_pipeline)
    monkeypatch.setattr(bbp, "build_bb_pipeline", build)
    code = app.main(["--mode", "builder", "--loop", "--debug-out", str(tmp_path)], max_cycles=2)
    assert code == 0
    build.assert_called_once()
    factory.assert_called_once_with(3)
    assert len(list(tmp_path.glob("bb_cycle_*.json"))) == 2
    assert not fake.taps


def test_cli_loop_keyboard_interrupt_returns_130(monkeypatch):
    monkeypatch.setattr(bbp, "build_bb_pipeline", Mock(return_value=bbp.BBPipeline(*[Mock()] * 4)))
    monkeypatch.setattr(bbp, "run_bb_once", Mock(side_effect=KeyboardInterrupt))
    assert app.main(["--mode", "builder", "--loop"]) == 130


# ---------- T59: banner notifikasi Android, zoom resilience, warning katalog sekali ----------

from builder_base import notification_guard as ng  # noqa: E402
from core.contracts import BBox  # noqa: E402
from device.adb import ZoomOutUnavailableError  # noqa: E402
from device.config import ZOOM_OUT_RETRY_SETTLE_S  # noqa: E402

BANNER_BOX = BBox(140, 95, 2230, 310)


class RecordingClock(FakeClock):
    def __init__(self):
        super().__init__()
        self.sleeps = []

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        super().sleep(seconds)


def banner_on_calls(monkeypatch, *hits):
    """Deteksi banner (mock) True pada panggilan ke-n (1-based) saja; frame tetap fixture asli."""
    calls = {"n": 0}

    def detect(frame, profile=None):
        calls["n"] += 1
        return BANNER_BOX if calls["n"] in hits else None

    monkeypatch.setattr(ng, "detect_heads_up_banner", detect)
    return calls


def test_no_banner_summary_fields(frame, real_vision, tmp_path):
    device = FakeDevice([frame])
    result = run(device, real_vision, tmp_path)
    data = summary_of(result)
    assert data["banner_detected"] is False and data["banner_cleared"] is False
    assert data["notification_banner"] == []
    assert device.swipes == []


def test_dry_run_banner_only_warns_no_device_action(frame, real_vision, tmp_path, monkeypatch, caplog):
    banner_on_calls(monkeypatch, 1)
    device = FakeDevice([frame])
    with caplog.at_level(logging.WARNING):
        result = run(device, real_vision, tmp_path)
    assert result.status == "completed"
    assert device.swipes == [] and not device.taps
    assert device_calls(device) == ["screenshot"]
    assert ng.DRY_RUN_MESSAGE in caplog.text
    data = summary_of(result)
    assert data["banner_detected"] is True and data["banner_cleared"] is False
    assert data["notification_banner"][0]["stage"] == "stage_1"
    assert data["notification_banner"][0]["attempts"] == 0


def test_live_banner_swiped_away_before_stage_1_analysis(frame, real_vision, tmp_path, monkeypatch):
    banner_on_calls(monkeypatch, 1)
    device = FakeDevice([frame])
    detector = ScriptedDetector(["bb_scouting"] * 200 + ["bb_result"])
    clock = RecordingClock()
    result = run(device, real_vision, tmp_path, clock=clock, dry_run=False,
                 screen_detector=detector, max_stage=1)
    assert (result.status, result.stages_played) == ("completed", 1)
    cx, cy, _, ey = ng.swipe_dismiss_points(BANNER_BOX)
    assert device.swipes == [(cx, cy, cx, ey, ng.BANNER_SWIPE_DURATION_MS)]
    assert device_calls(device)[:3] == ["screenshot", "swipe", "screenshot"]
    assert clock.sleeps[0] == ng.BANNER_SETTLE_S
    data = summary_of(result)
    assert data["banner_detected"] is True and data["banner_cleared"] is True
    assert data["notification_banner"] == [
        {"stage": "stage_1", "detected": True, "cleared": True, "attempts": 1,
         "bbox": [140, 95, 2230, 310]}]


def test_live_banner_on_stage_2_is_cleared_before_stage_2_analysis(frame, real_vision, tmp_path,
                                                                    monkeypatch):
    banner_on_calls(monkeypatch, 2)  # panggilan 1 = Stage 1 (bersih), 2 = Stage 2 (banner)
    device = FakeDevice([frame])
    states = (["bb_home", "bb_attack_menu", "unknown"] + ["bb_scouting"] * 2
              + ["bb_stage_2_scouting"] * 2 + ["bb_stage_2_scouting"] * 3
              + ["bb_result"] * 2 + ["bb_result", "bb_home"])
    result = run(device, real_vision, tmp_path, dry_run=False, auto_nav=True,
                 screen_detector=ScriptedDetector(states))
    assert (result.status, result.stages_played) == ("completed", 2)
    cx, cy, _, ey = ng.swipe_dismiss_points(BANNER_BOX)
    assert device.swipes == [(cx, cy, cx, ey, ng.BANNER_SWIPE_DURATION_MS)]
    data = summary_of(result)
    assert [e["stage"] for e in data["notification_banner"]] == ["stage_2"]
    assert data["banner_cleared"] is True


def test_zoom_out_unavailable_is_fail_fast_without_settle(frame, real_vision, tmp_path, capsys):
    device = FakeDevice([frame])
    calls = []

    def unavailable():
        calls.append(1)
        raise ZoomOutUnavailableError("Koneksi uiautomator2 gagal")

    device.zoom_out = unavailable  # type: ignore[method-assign]
    clock = RecordingClock()
    result = run(device, zoomed_vision(frame, real_vision), tmp_path, clock=clock, dry_run=False,
                 screen_detector=ScriptedDetector(["bb_scouting"]))
    assert (result.status, result.exit_code) == ("zoom_required", 1)
    assert len(calls) == 1 and clock.sleeps == []
    assert summary_of(result)["zoom_out_attempts"] == 1
    assert bbp.ZOOM_MESSAGE in capsys.readouterr().out
    assert not device.taps and device.swipes == []


def test_zoom_out_transient_error_settles_then_gives_up_after_two(frame, real_vision, tmp_path, capsys):
    device = FakeDevice([frame])
    calls = []

    def flaky():
        calls.append(1)
        raise RuntimeError("Gesture pinch-in gagal: jsonrpc")

    device.zoom_out = flaky  # type: ignore[method-assign]
    clock = RecordingClock()
    result = run(device, zoomed_vision(frame, real_vision), tmp_path, clock=clock, dry_run=False,
                 screen_detector=ScriptedDetector(["bb_scouting"]))
    assert (result.status, result.exit_code) == ("zoom_required", 1)
    assert len(calls) == bbp.MAX_ZOOM_OUT_RETRIES == 2
    assert clock.sleeps == [ZOOM_OUT_RETRY_SETTLE_S]  # jeda hanya di antara percobaan
    assert "Silakan zoom out manual di game sebelum analisis ulang." in capsys.readouterr().out


def test_catalog_warning_logged_once_at_start_across_loop(frame, monkeypatch, tmp_path, caplog):
    import device as device_module
    import strategy.llm as llm_module
    from builder_base import catalog

    monkeypatch.setattr(catalog, "_warned_unverified", False)
    monkeypatch.setattr(bbp, "_catalog_status_logged", False)
    monkeypatch.setattr(llm_module, "make_openai_llm", Mock(side_effect=RuntimeError("env belum diisi")))
    monkeypatch.setattr(llm_module, "resolve_timeout", lambda: 3)
    fake = FakeDevice([frame])
    monkeypatch.setattr(device_module, "ADBDevice", lambda serial=None: fake)
    monkeypatch.setattr(app.config, "LOOP_DELAY_S", 0)
    with caplog.at_level(logging.INFO):
        code = app.main(["--mode", "builder", "--loop", "--debug-out", str(tmp_path)], max_cycles=3)
    assert code == 0
    assert len(list(tmp_path.glob("bb_cycle_*.json"))) == 3
    messages = [r.getMessage() for r in caplog.records]
    warned = [i for i, m in enumerate(messages) if "belum diverifikasi live" in m]
    cycles = [i for i, m in enumerate(messages) if m.startswith("BB cycle status=")]
    assert len(warned) == 1 and len(cycles) == 3
    assert warned[0] < cycles[0]  # dicatat saat start, bukan di tengah siklus


def test_log_bb_catalog_status_once_is_idempotent(monkeypatch, caplog):
    from builder_base import catalog

    monkeypatch.setattr(catalog, "_warned_unverified", False)
    monkeypatch.setattr(bbp, "_catalog_status_logged", False)
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            bbp.log_bb_catalog_status_once()
        catalog.lookup_bb_unit("barbarian")
    assert sum("belum diverifikasi live" in r.getMessage() for r in caplog.records) == 1
