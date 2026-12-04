"""Offline benchmark checks; artifacts stay inside pytest's tmp_path."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests import benchmark_main as benchmark


def test_offline_smoke(tmp_path, monkeypatch, capsys):
    import device
    import socket
    import strategy.llm
    import subprocess

    monkeypatch.chdir(tmp_path)
    forbidden = Mock(side_effect=AssertionError("Live access forbidden"))
    monkeypatch.setattr(device, "ADBDevice", forbidden)
    monkeypatch.setattr(benchmark.app, "build_pipeline", forbidden)
    monkeypatch.setattr(strategy.llm, "make_openai_llm", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    keys = ("MIN_GOLD", "MIN_ELIXIR", "MIN_DARK_ELIXIR")
    thresholds = tuple(getattr(benchmark.app.config, key) for key in keys)
    output = tmp_path / "smoke"
    assert benchmark.main(["--fixtures", "1", "--warmup", "0", "--out", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads((output / "benchmark.json").read_text())
    assert report["mode"] == "offline_pc_replay"
    assert report["fixtures"] == 1 and report["warmup"] == 0
    assert report["vision_cold_init_s"] >= 0
    assert set(report["timing"]) == set(benchmark.STAGES)
    for stats in report["timing"].values():
        assert 0 <= stats["min"] == stats["median"] == stats["max"]
    assert len(report["summaries"]) == 1
    summary = json.loads(Path(report["summaries"][0]).read_text())
    assert summary["dry_run"] and summary["status"] == "completed"
    assert summary["fallback_reason"] is None
    assert summary["action_count"] > 0
    assert all(path.is_relative_to(output) for path in tmp_path.rglob("*") if path.is_file())
    assert not (tmp_path / "debug_out").exists()
    assert thresholds == tuple(getattr(benchmark.app.config, key) for key in keys)
    forbidden.assert_not_called()


def test_defaults_unique_outputs_and_warmup_excluded(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(benchmark, "Vision", Mock())
    devices, calls = [], []

    def replay(fixture):
        devices.append(fixture)
        return Mock(taps=[], swipes=[])

    def run_once(device, vision, planner, executor, *, dry_run, debug_out):
        assert dry_run
        debug_out.mkdir(parents=True)
        value = 999 if debug_out.name.startswith("warmup") else len(calls)
        calls.append(debug_out)
        path = debug_out / "cycle.json"
        path.write_text(json.dumps({"fallback_reason": None,
                                   "timing": dict.fromkeys(benchmark.STAGES, value)}))
        return Mock(status="completed", exit_code=0, summary_path=path)

    monkeypatch.setattr(benchmark, "ReplayDevice", replay)
    monkeypatch.setattr(benchmark.app, "run_once", run_once)
    reports = []
    for _ in range(2):
        calls.clear()
        devices.clear()
        assert benchmark.main([]) == 0
        reports.append(json.loads(capsys.readouterr().out))
        assert len(calls) == 6
        assert len(set(devices[1:])) == 5
        assert all(stats == {"median": 3, "min": 1, "max": 5}
                   for stats in reports[-1]["timing"].values())
        assert len(reports[-1]["summaries"]) == 5
    assert reports[0]["output"] != reports[1]["output"]
    assert all(Path(report["output"]).is_relative_to(tmp_path / "debug_out")
               for report in reports)


@pytest.mark.parametrize("args", [
    ["--fixtures", "0"], ["--fixtures", "-1"], ["--fixtures", "999999"],
    ["--warmup", "-1"],
])
def test_invalid_counts_do_not_write(args, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        benchmark.main(args)
    assert exc.value.code == 2
    assert list(tmp_path.iterdir()) == []
