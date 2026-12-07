import json
import sys
import textwrap
import time
from pathlib import Path

import pytest

from executor import config as executor_config
from ui.services.runner import BotRunner, RunConfig, build_cli_args, validate_run_config


def _write_script(path: Path, contents: str) -> Path:
    path.write_text(textwrap.dedent(contents), encoding="utf-8")
    return path


def test_validate_run_config_rejects_live_without_exact_confirmation(tmp_path):
    with pytest.raises(ValueError, match='Mode live wajib konfirmasi persis "ya"'):
        validate_run_config(RunConfig(live=True, live_confirm="Ya"), tmp_path)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"debug_out": "../outside"},
        {"debug_out": "debug_out/../../outside"},
        {"debug_out": "elsewhere/output"},
        {"memory_file": "../outside.json"},
    ],
)
def test_validate_run_config_rejects_paths_outside_allowed_roots(tmp_path, kwargs):
    with pytest.raises(ValueError):
        validate_run_config(RunConfig(**kwargs), tmp_path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("min_gold", -1),
        ("min_elixir", 1.5),
        ("min_de", True),
        ("max_skips", 0),
        ("max_skips", -2),
    ],
)
def test_validate_run_config_rejects_invalid_loot_limits(tmp_path, field, value):
    with pytest.raises(ValueError):
        validate_run_config(RunConfig(**{field: value}), tmp_path)


def test_validate_defaults_debug_directory_and_cli_args(tmp_path):
    config = RunConfig(
        mode="builder",
        loop=True,
        auto_nav=True,
        serial="device-1",
        min_gold=200,
        min_elixir=300,
        min_de=10,
        max_skips=5,
        bb_max_stage=1,
        bb_fast_deploy=True,
        memory_file="state/memory.json",
    )

    args = build_cli_args(config, tmp_path)

    assert args[:5] == ["main.py", "--mode", "builder", "--loop", "--auto-nav"]
    assert args[5:7] == ["--debug-out", config.debug_out]
    assert config.debug_out.replace("\\", "/").startswith("debug_out/ui_builder_")
    assert "--serial" in args and args[args.index("--serial") + 1] == "device-1"
    assert ["--bb-max-stage", "1"] == args[args.index("--bb-max-stage"):args.index("--bb-max-stage") + 2]
    assert "--bb-fast-deploy" in args
    assert args[-2:] == ["--memory-file", "state\\memory.json"]


def test_build_cli_args_home_omits_builder_flags_and_honors_no_memory(tmp_path):
    config = RunConfig(
        mode="home",
        debug_out="debug_out/home",
        no_memory=True,
        memory_file="state/ignored.json",
    )

    args = build_cli_args(config, tmp_path)

    assert args == [
        "main.py", "--mode", "home", "--once", "--auto-nav",
        "--debug-out", "debug_out\\home", "--no-memory",
    ]


def test_start_parses_logs_files_and_sanitizes_status(tmp_path):
    script = _write_script(
        tmp_path / "dummy_bot.py",
        """
        import pathlib
        import sys
        import time

        args = sys.argv[1:]
        debug = pathlib.Path(args[args.index("--debug-out") + 1])
        target = debug / "ui_builder_20261207_134500"
        target.mkdir(parents=True)
        print("INFO BB_HOME", flush=True)
        print("WARNING BB_MATCHING: mencari lawan", flush=True)
        print("INFO STAGE_1_SCOUTING", flush=True)
        print("INFO Swap BB boxer->giant", flush=True)
        print("INFO stage_1_plan via LLM", flush=True)
        print("INFO BB stage=1 executed action", flush=True)
        print("INFO BB_RESULT layar hasil", flush=True)
        print("WARNING Banner notifikasi Android terdeteksi", flush=True)
        (target / "bb_stage1_overlay_abc12345.png").write_bytes(b"png")
        (target / "cycle_001_cycle_data.json").write_text("{}", encoding="utf-8")
        """,
    )
    events = []
    runner = BotRunner(tmp_path, sys.executable, events.append, script)
    started = runner.start(RunConfig(live_confirm="token-should-not-leak"))

    deadline = time.monotonic() + 5
    while runner.status()["running"] and time.monotonic() < deadline:
        time.sleep(0.02)
    status = runner.status()

    assert started["mode"] == "builder"
    assert status["running"] is False
    assert status["state"] == "IDLE"
    assert status["exit_code"] == 0
    assert status["banner_detected"] is True
    assert status["last_swap_summary"] == "INFO Swap BB boxer->giant"
    assert status["latest_overlay"].replace("\\", "/").startswith("ui_builder_")
    assert status["latest_overlay"].endswith("bb_stage1_overlay_abc12345.png")
    assert status["latest_cycle_json"].replace("\\", "/").startswith("ui_builder_")
    assert status["latest_cycle_json"].endswith("cycle_001_cycle_data.json")
    assert "live_confirm" not in status["config"]
    assert all(event.get("type") != "log" or "token-should-not-leak" not in str(event) for event in events)
    assert {event["type"] for event in events} >= {"log", "overlay", "cycle_json", "exit"}
    states = {event["state"] for event in events if event["type"] == "state"}
    assert {"HOME", "MATCHING", "SCOUTING", "AUTO_SWAP", "PLANNING", "ATTACKING", "RESULT"} <= states
    logs = runner.get_logs(3)
    assert len(logs) == 3
    assert logs[-1]["level"] == "WARNING"
    assert json.dumps(status)


def test_start_live_gate_does_not_spawn_process(tmp_path):
    marker = tmp_path / "spawned"
    script = _write_script(
        tmp_path / "dummy_bot.py",
        f"""
        from pathlib import Path
        Path({str(marker)!r}).write_text("spawned", encoding="utf-8")
        """,
    )
    runner = BotRunner(tmp_path, sys.executable, entry_script=script)

    with pytest.raises(ValueError, match='Mode live wajib konfirmasi persis "ya"'):
        runner.start(RunConfig(live=True, live_confirm="no"))

    assert not marker.exists()
    assert runner.stop()["running"] is False


def test_start_live_passes_confirmation_and_loot_env_to_dummy(tmp_path):
    marker = tmp_path / "input.txt"
    script = _write_script(
        tmp_path / "dummy_bot.py",
        f"""
        import json
        import os
        import sys
        from pathlib import Path
        Path({str(marker)!r}).write_text(json.dumps({{
            "confirmation": sys.stdin.readline().strip(),
            "gold": os.environ.get("COCBOT_MIN_GOLD"),
            "elixir": os.environ.get("COCBOT_MIN_ELIXIR"),
            "dark_elixir": os.environ.get("COCBOT_MIN_DARK_ELIXIR"),
            "skips": os.environ.get("COCBOT_MAX_SKIPS"),
            "unbuffered": os.environ.get("PYTHONUNBUFFERED"),
            "openblas": os.environ.get("OPENBLAS_NUM_THREADS"),
            "omp": os.environ.get("OMP_NUM_THREADS"),
        }}), encoding="utf-8")
        """,
    )
    runner = BotRunner(tmp_path, sys.executable, entry_script=script)

    runner.start(RunConfig(
        live=True,
        live_confirm="ya",
        min_gold=10,
        min_elixir=20,
        min_de=30,
        max_skips=4,
    ))
    deadline = time.monotonic() + 5
    while runner.status()["running"] and time.monotonic() < deadline:
        time.sleep(0.02)

    payload = json.loads(marker.read_text(encoding="utf-8"))
    assert payload == {
        "confirmation": "ya",
        "gold": "10",
        "elixir": "20",
        "dark_elixir": "30",
        "skips": "4",
        "unbuffered": "1",
        "openblas": "1",
        "omp": "1",
    }


def test_stop_terminates_running_dummy_and_is_idempotent(tmp_path):
    script = _write_script(
        tmp_path / "dummy_bot.py",
        """
        import time
        print("INFO ready", flush=True)
        while True:
            time.sleep(0.1)
        """,
    )
    runner = BotRunner(tmp_path, sys.executable, entry_script=script)
    runner.start(RunConfig())

    with pytest.raises(RuntimeError, match="Bot sedang berjalan"):
        runner.start(RunConfig())
    stopped = runner.stop(timeout_s=2)

    assert stopped["running"] is False
    assert stopped["state"] == "IDLE"
    assert runner.stop()["running"] is False


def test_nonzero_child_exit_sets_error(tmp_path):
    script = _write_script(
        tmp_path / "dummy_bot.py",
        """
        print("ERROR failure", flush=True)
        raise SystemExit(7)
        """,
    )
    runner = BotRunner(tmp_path, sys.executable, entry_script=script)
    runner.start(RunConfig())

    deadline = time.monotonic() + 5
    while runner.status()["running"] and time.monotonic() < deadline:
        time.sleep(0.02)

    assert runner.status()["exit_code"] == 7
    assert runner.status()["state"] == "ERROR"


def test_executor_env_overrides_and_invalid_values_fall_back(monkeypatch):
    monkeypatch.setenv("COCBOT_MIN_GOLD", "42")
    monkeypatch.setenv("COCBOT_MIN_ELIXIR", "bad")
    monkeypatch.setenv("COCBOT_MIN_DARK_ELIXIR", "10")
    monkeypatch.setenv("COCBOT_MAX_SKIPS", "0")

    assert executor_config._env_int("COCBOT_MIN_GOLD", 150_000) == 42
    assert executor_config._env_int("COCBOT_MIN_ELIXIR", 150_000) == 150_000
    assert executor_config._env_int("COCBOT_MIN_DARK_ELIXIR", 0) == 10
    assert executor_config._env_int("COCBOT_MAX_SKIPS", 30, 1) == 30
