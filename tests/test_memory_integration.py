"""T54: memori taktik + pembaca hasil battle disambung ke pipeline HV (main.py) & BB.

Semua test memakai FakeDevice / ReplayDevice / fixture asli; tidak ada tap ke HP sungguhan.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import pytest

import main as app
from builder_base import pipeline as bbp
from builder_base.executor import BBExecutor
from builder_base.screen_state import BBScreenObservation
from builder_base.strategy import BBStrategy
from builder_base.vision import BBVision
from core.contracts import ArmySlot
from core.fakes import FakeExecutor, FakeDevice, FakeStrategy, FakeVision, sample_base
from strategy.memory import StrategyMemory
from tests.replay import ReplayDevice

FIXTURE = Path(__file__).parent / "fixtures" / "bases" / "base_001.png"


# ---------- helpers ----------

@pytest.fixture(scope="module")
def frame():
    """`base_001.png` tanpa 3 kartu spell HV (sama seperti tests/test_bb_pipeline.py)."""
    image = cv2.imread(str(FIXTURE))
    assert image is not None, FIXTURE
    out = image.copy()
    out[896:1075, 1135:1565] = image[896:1075, 1565:1995]
    return out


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
    def __init__(self, states):
        self.states = list(states)
        self.available = True
        self.result_available = True

    def classify(self, img, *, scouting_army_fn=None):
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        pos = (1200, 900) if state in ("bb_home", "bb_attack_menu", "bb_result") else None
        return BBScreenObservation(state=state, confidence=1.0, action_pos=pos,
                                   stage={"bb_scouting": 1, "bb_stage_2_scouting": 2}.get(state))


def run_bb(device, vision, tmp_path, **kw):
    clock = FakeClock()
    return bbp.run_bb_once(
        device, vision, kw.pop("strategy", None) or BBStrategy(use_llm=False),
        kw.pop("executor", None) or BBExecutor(debug_out=tmp_path, early_stop_poll_s=1.0),
        debug_out=tmp_path, clock=clock, sleep=clock.sleep, **kw,
    )


def summary_of(result):
    return json.loads(Path(result.summary_path).read_text(encoding="utf-8"))


def fake_reader(stars=2, pct=73):
    return Mock(return_value=SimpleNamespace(stars=stars, destruction_pct=pct))


ONE_STAGE_LIVE = ["bb_scouting"] * 200 + ["bb_result"]
TWO_STAGE_LIVE = (["bb_scouting"] * 2 + ["bb_stage_2_scouting"] * 5 + ["bb_result"])


# ---------- BB: time_to_first_action ----------

def test_bb_time_to_first_action_excludes_navigation(frame, real_vision, tmp_path, monkeypatch):
    nav_s = 0.3

    def slow_nav(device, detector, **kwargs):
        time.sleep(nav_s)  # awan matchmaking palsu (waktu nyata, tanpa device)
        return SimpleNamespace(status="scouting", taps=0, last_state="bb_scouting",
                               reason="scouting"), frame

    monkeypatch.setattr(bbp, "bb_navigate_to_scouting", slow_nav)
    monkeypatch.setattr(bbp, "bb_tap_return_home", lambda *a, **k: SimpleNamespace(
        status="home", taps=0, last_state="bb_home", reason="home"))
    result = run_bb(FakeDevice([frame]), real_vision, tmp_path, dry_run=False, auto_nav=True,
                    max_stage=1, screen_detector=ScriptedDetector(ONE_STAGE_LIVE))
    assert result.status == "completed"
    timing = summary_of(result)["timing"]
    assert timing["navigate"] >= nav_s
    # Sebelum T54 time_to_first_action diukur dari `started` sehingga >= navigate.
    assert timing["time_to_first_action"] < timing["total"] - timing["navigate"]


# ---------- BB: overlay unik per siklus ----------

def test_bb_overlays_unique_per_cycle(frame, real_vision, tmp_path):
    first = run_bb(FakeDevice([frame]), real_vision, tmp_path)
    second = run_bb(FakeDevice([frame]), real_vision, tmp_path)
    assert first.status == second.status == "completed"
    overlays = sorted(tmp_path.glob("bb_stage1_overlay_*.png"))
    assert len(overlays) == 2
    paths = [summary_of(r)["stage_1_overlay"] for r in (first, second)]
    assert paths[0] != paths[1]
    assert {Path(p).name for p in paths} == {p.name for p in overlays}
    for result, path in zip((first, second), paths):
        assert Path(path).name == f"bb_stage1_overlay_{result.summary_path.stem[9:17]}.png"
    # Salinan "terbaru" dengan nama lama tetap ada (kompatibel dengan alat/tes lama).
    assert (tmp_path / "bb_stage1_overlay.png").is_file()


def test_bb_executor_without_overlay_name_still_works(frame, real_vision, tmp_path):
    calls = []

    class LegacyExecutor:
        def execute(self, plan, army, device, dry_run=True, *, stage=1, frame=None,
                    should_stop_fn=None, clock=None, sleep=None):
            calls.append(stage)
            return 0

    result = run_bb(FakeDevice([frame]), real_vision, tmp_path, executor=LegacyExecutor())
    assert result.status == "completed" and calls == [1]
    assert "stage_1_overlay" not in summary_of(result)


def test_bb_executor_default_overlay_name_unchanged(frame, real_vision, tmp_path):
    executor = BBExecutor(debug_out=tmp_path)
    army = real_vision.detect_army(frame)
    plan = BBStrategy(use_llm=False).plan_stage(real_vision.analyze_base(frame), army, stage=1)
    executor.execute(plan, army, FakeDevice([frame]), stage=1, frame=frame)
    assert executor.last_overlay_path == tmp_path / "bb_stage1_overlay.png"
    executor.execute(plan, army, FakeDevice([frame]), stage=1, frame=frame, overlay_name="x.png")
    assert executor.last_overlay_path == tmp_path / "x.png" and (tmp_path / "x.png").is_file()


# ---------- BB: outcome + memori ----------

def test_bb_live_records_outcome_and_memory(frame, real_vision, tmp_path):
    memory, reader = Mock(), fake_reader(2, 73)
    result = run_bb(FakeDevice([frame]), real_vision, tmp_path, dry_run=False, max_stage=1,
                    screen_detector=ScriptedDetector(ONE_STAGE_LIVE),
                    memory=memory, outcome_reader=reader)
    assert (result.status, result.stages_played) == ("completed", 1)
    reader.assert_called_once()
    assert reader.call_args.kwargs == {"mode": "builder"}
    data = summary_of(result)
    assert data["outcome"] == {"stars": 2, "destruction_pct": 73}
    assert data["memory_episodes_recorded"] == 1
    memory.record_episode.assert_called_once()
    kw = memory.record_episode.call_args.kwargs
    assert kw["mode"] == "builder" and kw["plan"] is result.stage_1_plan
    assert (kw["stars"], kw["destruction_pct"], kw["stage"], kw["stages_played"]) == (2, 73, 1, 1)
    assert kw["base"] is not None and kw["army"]
    assert isinstance(kw["fallback"], bool) and isinstance(kw["repairs"], int)


def test_bb_two_stage_records_stage_1_win_and_stage_2(frame, real_vision, tmp_path):
    memory, reader = Mock(), fake_reader(4, 140)
    result = run_bb(FakeDevice([frame]), real_vision, tmp_path, dry_run=False,
                    screen_detector=ScriptedDetector(TWO_STAGE_LIVE),
                    memory=memory, outcome_reader=reader)
    assert (result.status, result.stages_played) == ("completed", 2)
    calls = [c.kwargs for c in memory.record_episode.call_args_list]
    assert [(c["stage"], c["stages_played"]) for c in calls] == [(1, 2), (2, 2)]
    assert calls[0]["destruction_pct"] == 100 and calls[0]["plan"] is result.stage_1_plan
    assert (calls[1]["stars"], calls[1]["destruction_pct"]) == (4, 140)
    assert calls[1]["plan"] is result.stage_2_plan
    data = summary_of(result)
    assert data["memory_episodes_recorded"] == 2
    assert Path(data["stage_1_overlay"]).is_file() and Path(data["stage_2_overlay"]).is_file()


def test_bb_with_real_memory_file(frame, real_vision, tmp_path):
    memory = StrategyMemory(path=tmp_path / "mem.json")
    result = run_bb(FakeDevice([frame]), real_vision, tmp_path, dry_run=False, max_stage=1,
                    screen_detector=ScriptedDetector(ONE_STAGE_LIVE),
                    memory=memory, outcome_reader=fake_reader(3, 120))
    assert result.status == "completed"
    assert len(StrategyMemory(path=tmp_path / "mem.json").episodes) == 1
    assert "kosong" not in memory.report("builder")


def test_bb_failing_reader_and_memory_do_not_break_cycle(frame, real_vision, tmp_path):
    memory = Mock()
    memory.record_episode.side_effect = RuntimeError("disk penuh")
    reader = Mock(side_effect=ValueError("digit tidak terbaca"))
    result = run_bb(FakeDevice([frame]), real_vision, tmp_path, dry_run=False, max_stage=1,
                    screen_detector=ScriptedDetector(ONE_STAGE_LIVE),
                    memory=memory, outcome_reader=reader)
    assert (result.status, result.exit_code) == ("completed", 0)
    data = summary_of(result)
    assert data["outcome"] is None and data["memory_episodes_recorded"] == 0
    memory.record_episode.assert_called_once()


def test_bb_dry_run_never_records_memory(frame, real_vision, tmp_path):
    memory, reader = Mock(), fake_reader()
    result = run_bb(FakeDevice([frame]), real_vision, tmp_path, memory=memory, outcome_reader=reader)
    assert result.status == "completed"
    memory.record_episode.assert_not_called()
    reader.assert_not_called()
    assert summary_of(result)["outcome"] is None


# ---------- HV: outcome + memori ----------

def live_detector():
    return Mock(available=True, **{"is_result_screen.return_value": True})


def test_hv_live_records_outcome_and_memory(tmp_path):
    device, memory, reader = ReplayDevice(), Mock(), fake_reader(3, 100)
    strategy = FakeStrategy()
    result = app.run_once(device, FakeVision(), strategy, FakeExecutor(), dry_run=False,
                          debug_out=tmp_path, result_detector=live_detector(),
                          memory=memory, outcome_reader=reader)
    assert result.status == "completed"
    # scouting + poll hasil + satu screenshot read-only layar hasil
    assert device.screenshot_calls == 3
    reader.assert_called_once()
    assert reader.call_args.kwargs == {"mode": "home"}
    summary = json.loads(result.summary_path.read_text())
    assert summary["outcome"] == {"stars": 3, "destruction_pct": 100}
    assert summary["memory_recorded"] is True
    kw = memory.record_episode.call_args.kwargs
    assert kw["mode"] == "home" and kw["plan"] is result.plan
    assert (kw["stars"], kw["destruction_pct"]) == (3, 100)
    assert kw["base"] is not None and kw["army"]


def test_hv_without_memory_takes_no_extra_screenshot(tmp_path):
    device = ReplayDevice()
    result = app.run_once(device, FakeVision(), FakeStrategy(), FakeExecutor(), dry_run=False,
                          debug_out=tmp_path, result_detector=live_detector())
    assert result.status == "completed"
    assert device.screenshot_calls == 2
    summary = json.loads(result.summary_path.read_text())
    assert summary["outcome"] is None and summary["memory_recorded"] is False


def test_hv_failing_reader_and_memory_do_not_break_cycle(tmp_path):
    memory = Mock()
    memory.record_episode.side_effect = RuntimeError("disk penuh")
    reader = Mock(side_effect=ValueError("digit tidak terbaca"))
    result = app.run_once(ReplayDevice(), FakeVision(), FakeStrategy(), FakeExecutor(),
                          dry_run=False, debug_out=tmp_path, result_detector=live_detector(),
                          memory=memory, outcome_reader=reader)
    assert (result.status, result.exit_code) == ("completed", 0)
    summary = json.loads(result.summary_path.read_text())
    assert summary["outcome"] is None and summary["memory_recorded"] is False


def test_hv_timeout_or_dry_run_never_records(tmp_path, monkeypatch):
    monkeypatch.setattr(app.config, "RESULT_TIMEOUT_S", 2)
    memory, reader = Mock(), fake_reader()
    app.run_once(ReplayDevice(), FakeVision(), FakeStrategy(), FakeExecutor(),
                 debug_out=tmp_path, memory=memory, outcome_reader=reader)
    detector = Mock(available=True, **{"is_result_screen.return_value": False})
    clock = FakeClock()
    app.run_once(ReplayDevice(), FakeVision(), FakeStrategy(), FakeExecutor(), dry_run=False,
                 debug_out=tmp_path, result_detector=detector, clock=clock, sleep=clock.sleep,
                 memory=memory, outcome_reader=reader)
    memory.record_episode.assert_not_called()
    reader.assert_not_called()


# ---------- CLI ----------

def _seed_memory(path):
    memory = StrategyMemory(path=path)
    army = FakeVision().army
    memory.record_episode(mode="home", base=sample_base(), army=army, plan=None, stars=2,
                          destruction_pct=80)
    memory.record_episode(mode="builder", base=sample_base(), army=army, plan=None, stars=3,
                          destruction_pct=100)
    return memory


@pytest.mark.parametrize("mode", ["home", "builder"])
def test_cli_report_memory_offline(mode, tmp_path, monkeypatch, capsys):
    path = tmp_path / "mem.json"
    expected = _seed_memory(path).report()
    forbidden = Mock(side_effect=AssertionError("tidak boleh menyentuh device/LLM"))
    monkeypatch.setattr(app, "build_pipeline", forbidden)
    monkeypatch.setattr(bbp, "build_bb_pipeline", forbidden)
    assert app.main(["--mode", mode, "--report-memory", "--memory-file", str(path)]) == 0
    assert expected in capsys.readouterr().out
    forbidden.assert_not_called()


def test_cli_report_memory_missing_file_is_empty(tmp_path, capsys):
    assert app.main(["--report-memory", "--memory-file", str(tmp_path / "none.json")]) == 0
    assert "kosong" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [["--live"], ["--loop"], ["--no-memory"]])
def test_cli_report_memory_rejects_conflicts(extra, capsys):
    with pytest.raises(SystemExit) as exc:
        app.main(["--report-memory", *extra])
    assert exc.value.code == 2
    assert "--report-memory" in capsys.readouterr().err


def test_parser_memory_defaults():
    args = app.make_parser().parse_args([])
    assert args.memory_file == Path("debug_out/strategy_memory.json")
    assert args.no_memory is False and args.report_memory is False


@pytest.fixture
def offline_llm(monkeypatch):
    import strategy.llm as llm_module
    monkeypatch.setattr(llm_module, "make_openai_llm", Mock(side_effect=RuntimeError("env kosong")))
    monkeypatch.setattr(llm_module, "resolve_timeout", lambda: 3)


@pytest.mark.parametrize("no_memory", [False, True])
def test_build_pipeline_memory_wiring(no_memory, tmp_path, offline_llm):
    argv = ["--serial", "x", "--debug-out", str(tmp_path), "--memory-file", str(tmp_path / "m.json")]
    args = app.make_parser().parse_args(argv + (["--no-memory"] if no_memory else []))
    pipeline = app.build_pipeline(args)
    if no_memory:
        assert pipeline.memory is None and pipeline.strategy.memory is None
    else:
        assert isinstance(pipeline.memory, StrategyMemory)
        assert pipeline.memory.path == tmp_path / "m.json"
        assert pipeline.strategy.memory is pipeline.memory


@pytest.mark.parametrize("no_memory", [False, True])
def test_build_bb_pipeline_memory_wiring(no_memory, tmp_path, offline_llm):
    argv = ["--mode", "builder", "--serial", "x", "--debug-out", str(tmp_path),
            "--memory-file", str(tmp_path / "m.json")]
    args = app.make_parser().parse_args(argv + (["--no-memory"] if no_memory else []))
    pipeline = bbp.build_bb_pipeline(args)
    if no_memory:
        assert pipeline.memory is None and pipeline.strategy.memory is None
    else:
        assert isinstance(pipeline.memory, StrategyMemory)
        assert pipeline.strategy.memory is pipeline.memory
    army = [ArmySlot("barbarian", "troop", 5, (500, 980), True)]
    assert pipeline.strategy.plan_stage(sample_base(), army, stage=1).actions


def test_cli_home_loop_reuses_one_memory_instance(tmp_path, monkeypatch):
    memory, reader = object(), object()
    pipeline = app.Pipeline(*[Mock()] * 4, memory=memory, outcome_reader=reader)
    monkeypatch.setattr(app, "build_pipeline", Mock(return_value=pipeline))
    run = Mock(return_value=SimpleNamespace(exit_code=0, status="completed"))
    monkeypatch.setattr(app, "run_once", run)
    monkeypatch.setattr(app.time, "sleep", lambda s: None)
    assert app.main(["--loop", "--debug-out", str(tmp_path)], max_cycles=2) == 0
    assert run.call_count == 2
    assert all(c.kwargs["memory"] is memory and c.kwargs["outcome_reader"] is reader
               for c in run.call_args_list)


def test_cli_builder_loop_reuses_one_memory_instance(tmp_path, monkeypatch):
    memory = object()
    pipeline = bbp.BBPipeline(*[Mock()] * 4, memory=memory)
    monkeypatch.setattr(bbp, "build_bb_pipeline", Mock(return_value=pipeline))
    run = Mock(return_value=SimpleNamespace(exit_code=0))
    monkeypatch.setattr(bbp, "run_bb_once", run)
    monkeypatch.setattr(app.time, "sleep", lambda s: None)
    assert app.main(["--mode", "builder", "--loop", "--debug-out", str(tmp_path)], max_cycles=2) == 0
    assert run.call_count == 2
    assert all(c.kwargs["memory"] is memory for c in run.call_args_list)
    assert all("outcome_reader" not in c.kwargs for c in run.call_args_list)


def test_cli_mock_pipeline_passes_no_memory_kwargs(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "build_pipeline", Mock(return_value=Mock()))
    run = Mock(return_value=SimpleNamespace(exit_code=0))
    monkeypatch.setattr(app, "run_once", run)
    assert app.main(["--debug-out", str(tmp_path)]) == 0
    assert "memory" not in run.call_args.kwargs
