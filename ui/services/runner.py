from __future__ import annotations

import logging
import os
import re
import signal
import subprocess
import sys
import threading
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal


_LOGGER = logging.getLogger(__name__)


@dataclass
class RunConfig:
    mode: Literal["home", "builder"] = "builder"
    live: bool = False
    live_confirm: str = ""
    loop: bool = False
    auto_nav: bool = True
    debug_out: str = ""
    serial: str | None = None
    min_gold: int | None = None
    min_elixir: int | None = None
    min_de: int | None = None
    max_skips: int | None = None
    bb_max_stage: int = 2
    bb_fast_deploy: bool = False
    no_memory: bool = False
    memory_file: str | None = None


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _path_has_parent_traversal(path: Path) -> bool:
    return ".." in path.parts


def validate_run_config(config: RunConfig, repo_root: Path | str) -> None:
    root = Path(repo_root).resolve()
    if config.mode not in ("home", "builder"):
        raise ValueError('mode wajib "home" atau "builder"')
    if config.live and config.live_confirm != "ya":
        raise ValueError('Mode live wajib konfirmasi persis "ya"')
    if (
        isinstance(config.bb_max_stage, bool)
        or not isinstance(config.bb_max_stage, int)
        or config.bb_max_stage not in (1, 2)
    ):
        raise ValueError("bb_max_stage wajib 1 atau 2")

    for name in ("min_gold", "min_elixir", "min_de", "max_skips"):
        value = getattr(config, name)
        if value is None:
            continue
        minimum = 1 if name == "max_skips" else 0
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} wajib integer >= {minimum}")

    debug_root = (root / "debug_out").resolve()
    if not config.debug_out:
        config.debug_out = "debug_out/ui_{}_{}".format(
            config.mode, datetime.now().strftime("%Y%m%d_%H%M%S")
        )
    debug_path = Path(config.debug_out)
    if _path_has_parent_traversal(debug_path):
        raise ValueError("debug_out tidak boleh berisi path traversal")
    if not debug_path.is_absolute():
        debug_path = root / debug_path
    resolved_debug = debug_path.resolve()
    if not _is_relative_to(resolved_debug, debug_root):
        raise ValueError("debug_out wajib berada di dalam repo_root/debug_out")
    config.debug_out = str(resolved_debug.relative_to(root))

    if config.memory_file:
        memory_path = Path(config.memory_file)
        if _path_has_parent_traversal(memory_path):
            raise ValueError("memory_file tidak boleh berisi path traversal")
        if not memory_path.is_absolute():
            memory_path = root / memory_path
        resolved_memory = memory_path.resolve()
        if not _is_relative_to(resolved_memory, root):
            raise ValueError("memory_file wajib berada di dalam repo_root")
        config.memory_file = str(resolved_memory.relative_to(root))


def build_cli_args(config: RunConfig, repo_root: Path | str) -> list[str]:
    validate_run_config(config, repo_root)
    args = ["main.py", "--mode", config.mode]
    args.append("--loop" if config.loop else "--once")
    if config.live:
        args.append("--live")
    if config.auto_nav:
        args.append("--auto-nav")
    args.extend(("--debug-out", config.debug_out))
    if config.serial:
        args.extend(("--serial", config.serial))
    if config.mode == "builder":
        args.extend(("--bb-max-stage", str(config.bb_max_stage)))
        if config.bb_fast_deploy:
            args.append("--bb-fast-deploy")
    if config.no_memory:
        args.append("--no-memory")
    elif config.memory_file:
        args.extend(("--memory-file", config.memory_file))
    return args


_LEVEL_RE = re.compile(r"\b(DEBUG|INFO|WARNING|ERROR|CRITICAL)\b", re.IGNORECASE)


class BotRunner:
    _STATES = {
        "IDLE", "STARTING", "HOME", "MATCHING", "SCOUTING", "AUTO_SWAP",
        "PLANNING", "ATTACKING", "RESULT", "STOPPING", "ERROR",
    }

    def __init__(
        self,
        repo_root: Path | str,
        python_executable: Path | str | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        entry_script: Path | str | None = None,
    ):
        self.repo_root = Path(repo_root).resolve()
        self.python_executable = str(python_executable or sys.executable)
        self.entry_script = Path(entry_script) if entry_script else self.repo_root / "main.py"
        self.on_event = on_event
        self._lock = threading.RLock()
        self._logs: deque[dict[str, Any]] = deque(maxlen=2000)
        self._proc: subprocess.Popen[str] | None = None
        self._reader: threading.Thread | None = None
        self._watcher: threading.Thread | None = None
        self._watcher_stop = threading.Event()
        self._running = False
        self._stop_requested = False
        self._state = "IDLE"
        self._mode: str | None = None
        self._live = False
        self._started_at: str | None = None
        self._debug_out: str | None = None
        self._debug_dir: Path | None = None
        self._latest_overlay: str | None = None
        self._latest_cycle_json: str | None = None
        self._latest_overlay_mtime = -1
        self._latest_cycle_json_mtime = -1
        self._banner_detected = False
        self._last_swap_summary: str | None = None
        self._exit_code: int | None = None
        self._config: dict[str, Any] | None = None

    def _emit(self, event: dict[str, Any]) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(event)
        except Exception:
            _LOGGER.exception("BotRunner event callback failed")

    def _emit_state(self, state: str, *, force: bool = False) -> bool:
        if state not in self._STATES:
            return False
        with self._lock:
            changed = self._state != state
            if not changed and not force:
                return False
            self._state = state
            status_snap = self.status()
        self._emit({
            "type": "state",
            "state": state,
            "banner_detected": status_snap["banner_detected"],
            "last_swap_summary": status_snap["last_swap_summary"],
            "status": status_snap,
        })
        return True

    def _set_state(self, state: str) -> None:
        self._emit_state(state)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "pid": self._proc.pid if self._running and self._proc else None,
                "state": self._state,
                "mode": self._mode,
                "live": self._live,
                "started_at": self._started_at,
                "debug_out": self._debug_out,
                "latest_overlay": self._latest_overlay,
                "latest_cycle_json": self._latest_cycle_json,
                "banner_detected": self._banner_detected,
                "last_swap_summary": self._last_swap_summary,
                "exit_code": self._exit_code,
                "config": dict(self._config) if self._config is not None else None,
            }

    def _child_env(self, config: RunConfig) -> dict[str, str]:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        for field, variable in (
            ("min_gold", "COCBOT_MIN_GOLD"),
            ("min_elixir", "COCBOT_MIN_ELIXIR"),
            ("min_de", "COCBOT_MIN_DARK_ELIXIR"),
            ("max_skips", "COCBOT_MAX_SKIPS"),
        ):
            value = getattr(config, field)
            if value is not None:
                env[variable] = str(value)
        return env

    def start(self, config: RunConfig) -> dict[str, Any]:
        with self._lock:
            if self._running:
                raise RuntimeError("Bot sedang berjalan")
            validate_run_config(config, self.repo_root)
            args = build_cli_args(config, self.repo_root)
            command = [self.python_executable, str(self.entry_script), *args[1:]]
            popen_kwargs: dict[str, Any] = {
                "cwd": self.repo_root,
                "stdin": subprocess.PIPE,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "bufsize": 1,
                "env": self._child_env(config),
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            try:
                proc = subprocess.Popen(command, **popen_kwargs)
            except Exception:
                self._state = "IDLE"
                raise

            self._proc = proc
            self._running = True
            self._stop_requested = False
            self._state = "STARTING"
            self._mode = config.mode
            self._live = config.live
            self._started_at = datetime.now(timezone.utc).isoformat()
            self._debug_out = config.debug_out
            self._debug_dir = (self.repo_root / config.debug_out).resolve()
            self._latest_overlay = None
            self._latest_cycle_json = None
            self._latest_overlay_mtime = -1
            self._latest_cycle_json_mtime = -1
            self._banner_detected = False
            self._last_swap_summary = None
            self._exit_code = None
            status_config = asdict(config)
            status_config.pop("live_confirm", None)
            self._config = status_config
            if proc.stdin is not None:
                if config.live:
                    proc.stdin.write("ya\n")
                    proc.stdin.flush()
                proc.stdin.close()

            self._watcher_stop.clear()
            self._watcher = threading.Thread(
                target=self._watch_debug_files, name="cocbot-debug-watcher", daemon=True
            )
            self._reader = threading.Thread(
                target=self._read_process, args=(proc,), name="cocbot-log-reader", daemon=True
            )
            self._watcher.start()
            self._reader.start()
        return self.status()

    def _parse_log_line(self, line: str) -> None:
        level_match = _LEVEL_RE.search(line)
        level = level_match.group(1).upper() if level_match else "INFO"
        if level == "CRITICAL":
            level = "ERROR"
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": level,
            "message": line.rstrip("\r\n"),
        }
        with self._lock:
            self._logs.append(entry)
        self._emit({"type": "log", "entry": entry})

        text = line.lower()
        banner_changed = False
        if "banner notifikasi android" in text:
            with self._lock:
                if not self._banner_detected:
                    self._banner_detected = True
                    banner_changed = True
        emitted_state = False
        if "swap bb" in text:
            with self._lock:
                self._last_swap_summary = line.strip()
            emitted_state = self._emit_state("AUTO_SWAP", force=True)
        elif "bb_result" in text or "layar hasil" in text:
            emitted_state = self._emit_state("RESULT")
        elif "stage_1_plan" in text or "stage_2_plan" in text or "llm" in text:
            emitted_state = self._emit_state("PLANNING")
        elif "attacking" in text or "executed action" in text:
            emitted_state = self._emit_state("ATTACKING")
        elif "scouting" in text or "stage_1_scouting" in text or "stage_2_scouting" in text:
            emitted_state = self._emit_state("SCOUTING")
        elif "bb_matching" in text or "mencari lawan" in text:
            emitted_state = self._emit_state("MATCHING")
        elif "bb_home" in text or re.search(r"\bhome\b", text):
            emitted_state = self._emit_state("HOME")
        if banner_changed and not emitted_state:
            with self._lock:
                current_state = self._state
            self._emit_state(current_state, force=True)

    def _read_process(self, proc: subprocess.Popen[str]) -> None:
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    self._parse_log_line(line)
        finally:
            exit_code = proc.wait()
            self._watcher_stop.set()
            if self._watcher is not None and self._watcher is not threading.current_thread():
                self._watcher.join(timeout=1.0)
            with self._lock:
                stopped = self._stop_requested
                self._running = False
                self._exit_code = exit_code
                self._state = "IDLE" if exit_code == 0 or stopped else "ERROR"
                self._proc = None
            self._emit({
                "type": "exit",
                "exit_code": exit_code,
                "status": self.status(),
            })

    def _watch_debug_files(self) -> None:
        known: dict[Path, tuple[int, int]] = {}
        debug_root = (self.repo_root / "debug_out").resolve()
        while True:
            with self._lock:
                debug_dir = self._debug_dir
            if debug_dir is not None and debug_dir.is_dir():
                try:
                    files = list(debug_dir.rglob("*.png")) + list(debug_dir.rglob("*cycle_*.json"))
                except OSError:
                    files = []
                observed = []
                for path in files:
                    try:
                        stat = path.stat()
                        signature = (stat.st_mtime_ns, stat.st_size)
                    except OSError:
                        continue
                    observed.append((stat.st_mtime_ns, path, signature))
                for modified_at, path, signature in sorted(observed, key=lambda item: item[0]):
                    if known.get(path) == signature:
                        continue
                    known[path] = signature
                    relative = path.relative_to(debug_root).as_posix()
                    is_overlay = path.suffix.lower() == ".png"
                    with self._lock:
                        if is_overlay:
                            if modified_at >= self._latest_overlay_mtime:
                                self._latest_overlay = relative
                                self._latest_overlay_mtime = modified_at
                        else:
                            if modified_at >= self._latest_cycle_json_mtime:
                                self._latest_cycle_json = relative
                                self._latest_cycle_json_mtime = modified_at
                        status_snap = self.status()
                    self._emit({
                        "type": "overlay" if is_overlay else "cycle_json",
                        "path": relative,
                        "kind": "overlay" if is_overlay else "cycle_json",
                        "latest_overlay": status_snap["latest_overlay"],
                        "latest_cycle_json": status_snap["latest_cycle_json"],
                        "status": status_snap,
                    })
            if self._watcher_stop.is_set():
                return
            self._watcher_stop.wait(0.2)

    def stop(self, timeout_s: float = 5.0) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            if not self._running or proc is None:
                return self.status()
            self._stop_requested = True
            self._state = "STOPPING"
            status_snap = self.status()
        self._emit({
            "type": "state",
            "state": "STOPPING",
            "banner_detected": status_snap["banner_detected"],
            "last_swap_summary": status_snap["last_swap_summary"],
            "status": status_snap,
        })

        try:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.send_signal(signal.SIGINT)
        except (OSError, ProcessLookupError):
            pass
        wait_s = max(0.0, timeout_s) / 2.0
        try:
            proc.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=wait_s)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                proc.wait()
        reader = self._reader
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=max(1.0, timeout_s))
        return self.status()

    def get_logs(self, limit: int = 300) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        with self._lock:
            return list(self._logs)[-limit:]
