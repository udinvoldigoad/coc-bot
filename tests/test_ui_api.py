"""Full end-to-end REST + WebSocket integration QA suite for the UI backend (T67).

Exercises `create_app` wired to a REAL `BotRunner` spawning dummy Python subprocesses
in `tmp_path`, plus real `check_adb`, `ping_llm`, `calibration_status`, `ScreenshotMirror`,
`HistoryScanner`, `StrategyMemory`, and `ConfigStore`. Zero real ADB / phone taps.
"""

from __future__ import annotations

import functools
import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ui.api_models import API_VERSION
from ui.server import create_app
from ui.services.config_store import MASK
from ui.services.history import HistoryScanner
from ui.services.preflight import (
    ScreenshotMirror,
    calibration_status,
    check_adb,
    ping_llm,
)

REAL_REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_URL = "http://127.0.0.1:8765"
TEST_API_KEY = "sk-qa-integration-key-112233445566"


# ---------- dummy bot script & test helpers ----------

DUMMY_BOT_SCRIPT = """\
from __future__ import annotations

import json
import pathlib
import signal
import struct
import sys
import time
import zlib

stop_flag = False


def _handle_stop(signum, frame):
    global stop_flag
    stop_flag = True


for _sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
    _sig = getattr(signal, _sig_name, None)
    if _sig is not None:
        try:
            signal.signal(_sig, _handle_stop)
        except (OSError, ValueError):
            pass


def _tiny_png_bytes() -> bytes:
    # Minimal valid 2x2 RGB PNG without external dependencies in child process
    width, height = 2, 2
    raw_rows = b"\\x00" + (b"\\x12\\x34\\x56" * width)
    raw = raw_rows * height

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\\x89PNG\\r\\n\\x1a\\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def main() -> int:
    args = sys.argv[1:]
    loop_mode = "--loop" in args
    debug_arg = args[args.index("--debug-out") + 1] if "--debug-out" in args else "debug_out/ui_dummy"
    out_dir = pathlib.Path(debug_arg)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("INFO [bb] state=BB_HOME siap di desa builder", flush=True)
    time.sleep(0.03)
    print("INFO [bb] state=BB_MATCHING mencari lawan", flush=True)
    time.sleep(0.03)
    print("INFO [bb] state=STAGE_1_SCOUTING analisis base lawan", flush=True)
    time.sleep(0.03)
    print("INFO [bb] Swap BB raging_barbarian -> boxer_giant (slot 1)", flush=True)
    time.sleep(0.03)
    print("INFO [bb] stage_1_plan disusun lewat LLM", flush=True)
    time.sleep(0.03)
    print("INFO [bb] state=STAGE_1_ATTACKING executed action deploy", flush=True)
    print("WARNING [guard] Banner notifikasi Android terdeteksi di y=42", flush=True)

    overlay_file = out_dir / "bb_stage1_overlay_qa0001.png"
    overlay_file.write_bytes(_tiny_png_bytes())

    cycle_payload = {
        "timestamp": "2026-12-07T10:00:00+00:00",
        "mode": "builder",
        "dry_run": "--live" not in args,
        "status": "completed",
        "stages_played": 1,
        "stage_1_action_count": 8,
        "stage_2_action_count": 0,
        "banner_detected": True,
        "stage_1_overlay": str(overlay_file.resolve()),
        "timing": {"time_to_first_action": 3.2, "total": 48.5},
        "outcome": {"stars": 3, "destruction_pct": 100},
        "stage_1_swaps": {
            "executed": True,
            "swaps": [{"slot": 1, "from_unit": "raging_barbarian", "to_unit": "boxer_giant"}],
        },
        "fallback_reasons": [],
        "error": None,
    }
    (out_dir / "bb_cycle_qa0001.json").write_text(json.dumps(cycle_payload), encoding="utf-8")

    print("INFO [bb] state=BB_RESULT layar hasil serangan selesai", flush=True)

    if loop_mode:
        while not stop_flag:
            time.sleep(0.05)
        print("INFO [bb] loop berhenti bersih karena sinyal stop", flush=True)
        return 0

    # Keep process alive briefly so BotRunner file watcher (0.2s interval) observes artifacts
    time.sleep(0.45)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""


class ManualClock:
    def __init__(self, initial: float = 5000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now


class ReadOnlyMockADBDevice:
    """Mock ADBDevice that supports only screen_size() & screenshot() and forbids any touch input."""

    instances: list["ReadOnlyMockADBDevice"] = []
    screenshot_calls: int = 0
    screen_size_calls: int = 0
    fail_mode: bool = False
    current_size: tuple[int, int] = (2400, 1080)

    def __init__(self, serial: str | None = None) -> None:
        self.serial = serial
        self.tap_calls = 0
        self.swipe_calls = 0
        ReadOnlyMockADBDevice.instances.append(self)

    @classmethod
    def reset(cls, *, size: tuple[int, int] = (2400, 1080), fail: bool = False) -> None:
        cls.instances = []
        cls.screenshot_calls = 0
        cls.screen_size_calls = 0
        cls.current_size = size
        cls.fail_mode = fail

    def screen_size(self) -> tuple[int, int]:
        ReadOnlyMockADBDevice.screen_size_calls += 1
        if ReadOnlyMockADBDevice.fail_mode:
            raise RuntimeError("ADB device offline")
        return ReadOnlyMockADBDevice.current_size

    def screenshot(self) -> np.ndarray:
        ReadOnlyMockADBDevice.screenshot_calls += 1
        if ReadOnlyMockADBDevice.fail_mode:
            raise RuntimeError("ADB device disconnected")
        w, h = ReadOnlyMockADBDevice.current_size
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :, 0] = 32
        frame[:, :, 1] = 96
        frame[:, :, 2] = 180
        return frame

    def tap(self, *args: Any, **kwargs: Any) -> None:  # pragma: no cover - safety trap
        self.tap_calls += 1
        raise AssertionError("FATAL: UI endpoint tidak boleh memanggil ADBDevice.tap()!")

    def swipe(self, *args: Any, **kwargs: Any) -> None:  # pragma: no cover - safety trap
        self.swipe_calls += 1
        raise AssertionError("FATAL: UI endpoint tidak boleh memanggil ADBDevice.swipe()!")


def _make_png_bytes(width: int = 64, height: int = 36) -> bytes:
    img = np.full((height, width, 3), (20, 140, 220), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _setup_workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    (root / "debug_out").mkdir(parents=True)
    (root / "main.py").write_text(textwrap.dedent(DUMMY_BOT_SCRIPT), encoding="utf-8")
    (root / ".env").write_text(
        "# QA temporary env\n"
        "CUSTOM_UNMANAGED=preserve_value\n"
        "LLM_BASE_URL=http://127.0.0.1:20128/v1\n"
        f"LLM_API_KEY={TEST_API_KEY}\n"
        "LLM_MODEL=cx/gpt-5.4\n"
        "LLM_TIMEOUT_S=30\n"
        "LLM_REASONING_EFFORT=medium\n"
        "COCBOT_MIN_GOLD=200000\n"
        "COCBOT_MIN_ELIXIR=200000\n"
        "COCBOT_MIN_DARK_ELIXIR=1500\n"
        "COCBOT_MAX_SKIPS=20\n",
        encoding="utf-8",
    )
    return root


# ---------- 1. Health & Preflight ----------

def test_health_endpoint_returns_ok_and_metadata(tmp_path: Path) -> None:
    root = _setup_workspace(tmp_path)
    app = create_app(repo_root=root, python_executable=sys.executable)
    with TestClient(app, base_url=BASE_URL) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["version"] == API_VERSION
        assert Path(body["repo_root"]) == root.resolve()


@pytest.mark.parametrize(
    "adb_listing,screen_size,llm_mode,expected_adb_status,expected_llm_online,expected_ready",
    [
        (
            "List of devices attached\nR58N999QA device product:a52 model:SM_A525F transport_id:4\n\n",
            (2400, 1080),
            "online",
            "ready",
            True,
            True,
        ),
        (
            "List of devices attached\nR58N999QA device product:a52 model:SM_A525F transport_id:4\n\n",
            (1080, 2400),
            "online",
            "portrait",
            True,
            False,
        ),
        (
            "List of devices attached\n\n",
            (2400, 1080),
            "online",
            "disconnected",
            True,
            False,
        ),
        (
            "List of devices attached\nR58N999QA device product:a52 model:SM_A525F transport_id:4\n\n",
            (2400, 1080),
            "offline",
            "ready",
            False,
            False,
        ),
    ],
)
def test_preflight_adb_llm_online_offline_and_real_calibration(
    tmp_path: Path,
    adb_listing: str,
    screen_size: tuple[int, int],
    llm_mode: str,
    expected_adb_status: str,
    expected_llm_online: bool,
    expected_ready: bool,
) -> None:
    root = _setup_workspace(tmp_path)
    ReadOnlyMockADBDevice.reset(size=screen_size, fail=False)
    adb_cmds: list[list[str]] = []

    def fake_adb_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        adb_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=adb_listing.encode("utf-8"), stderr=b"")

    def mock_httpx_handler(request: httpx.Request) -> httpx.Response:
        if llm_mode == "offline":
            raise httpx.ConnectError("9Router connection refused", request=request)
        assert request.url.path.endswith("/models")
        assert request.headers.get("authorization") == f"Bearer {TEST_API_KEY}"
        return httpx.Response(
            200,
            json={"data": [{"id": "cx/gpt-5.4"}, {"id": "cx/claude-sonnet"}]},
        )

    real_adb_checker = functools.partial(
        check_adb,
        which=lambda _: "C:/platform-tools/adb.exe",
        run=fake_adb_run,
        device_factory=lambda serial: ReadOnlyMockADBDevice(serial),
    )
    real_llm_pinger = functools.partial(
        ping_llm,
        transport=httpx.MockTransport(mock_httpx_handler),
    )
    # Use REAL calibration_status pointed at the actual cocbot repository root
    real_calib_fn = lambda _root: calibration_status(REAL_REPO_ROOT)

    app = create_app(
        repo_root=root,
        python_executable=sys.executable,
        adb_checker=real_adb_checker,
        llm_pinger=real_llm_pinger,
        calibration_fn=real_calib_fn,
    )

    with TestClient(app, base_url=BASE_URL) as client:
        resp = client.get("/api/preflight")

    assert resp.status_code == 200
    assert TEST_API_KEY not in resp.text
    payload = resp.json()

    # Verify read-only ADB command invocation & status
    assert adb_cmds == [["adb", "devices", "-l"]]
    assert payload["adb"]["status"] == expected_adb_status
    if expected_adb_status == "portrait":
        assert payload["adb"]["error"] == "Buka Clash of Clans dulu"
    if expected_adb_status == "ready":
        assert (payload["adb"]["width"], payload["adb"]["height"]) == (2400, 1080)
        assert payload["adb"]["orientation"] == "landscape"

    # Verify 9Router online/offline & latency
    assert payload["llm"]["online"] is expected_llm_online
    assert "models" not in payload["llm"]
    if expected_llm_online:
        assert isinstance(payload["llm"]["latency_ms"], (int, float))
        assert payload["llm"]["latency_ms"] >= 0.0
        assert payload["llm"]["models_count"] == 2
        assert payload["llm"]["model_available"] is True
    else:
        assert payload["llm"]["latency_ms"] is None
        assert payload["llm"]["error"]

    # Verify real repository calibration flags
    cal = payload["calibration"]
    assert cal["bb_ui"] is True
    assert cal["bb_swap"] is True
    assert cal["notification_guard"] is True
    assert cal["bb_swap_targets"] >= 7

    assert payload["ready"] is expected_ready
    assert payload["runner_available"] is True
    assert all(inst.tap_calls == 0 and inst.swipe_calls == 0 for inst in ReadOnlyMockADBDevice.instances)


# ---------- 2. Read-only Device Screenshot Mirror ----------

def test_device_screenshot_jpeg_headers_rate_limit_and_disconnected_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _setup_workspace(tmp_path)
    clock = ManualClock(10_000.0)
    ReadOnlyMockADBDevice.reset(size=(2400, 1080), fail=False)

    # Patch real device.adb.ADBDevice so default ScreenshotMirror factory is exercised
    import device.adb as adb_mod

    monkeypatch.setattr(adb_mod, "ADBDevice", ReadOnlyMockADBDevice)
    mirror = ScreenshotMirror(clock=clock, min_interval_s=1.5, force_interval_s=1.0)
    app = create_app(repo_root=root, python_executable=sys.executable, screenshot_mirror=mirror)

    with TestClient(app, base_url=BASE_URL) as client:
        # First call -> cache miss, valid resized JPEG + screen dimension headers
        r1 = client.get("/api/device/screenshot")
        assert r1.status_code == 200
        assert r1.headers["content-type"] == "image/jpeg"
        assert r1.headers["x-screen-width"] == "2400"
        assert r1.headers["x-screen-height"] == "1080"
        assert r1.headers["x-cache"] == "miss"
        assert r1.headers["x-captured-at"]
        assert ReadOnlyMockADBDevice.screenshot_calls == 1

        decoded = cv2.imdecode(np.frombuffer(r1.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.ndim == 3
        assert decoded.shape[1] == 1280  # scaled down from 2400 to max_width=1280

        # Rapid second call (0.3s later) -> MUST serve from cache without calling screenshot() twice
        clock.now += 0.3
        r2 = client.get("/api/device/screenshot")
        assert r2.status_code == 200
        assert r2.headers["x-cache"] == "hit"
        assert r2.content == r1.content
        assert ReadOnlyMockADBDevice.screenshot_calls == 1

        # After min_interval_s (1.6s later) and device disconnects -> clean HTTP 503 JSON, 0 taps
        clock.now += 1.6
        ReadOnlyMockADBDevice.fail_mode = True
        r3 = client.get("/api/device/screenshot")
        assert r3.status_code == 503
        err_body = r3.json()
        assert err_body["error"] == "device_unavailable"
        assert "detail" in err_body
        assert ReadOnlyMockADBDevice.screenshot_calls == 2
        assert all(inst.tap_calls == 0 and inst.swipe_calls == 0 for inst in ReadOnlyMockADBDevice.instances)


# ---------- 3. End-to-End Real BotRunner via HTTP + WebSocket ----------

def test_e2e_real_bot_runner_start_websocket_telemetry_and_artifacts(tmp_path: Path) -> None:
    root = _setup_workspace(tmp_path)
    # runner=None -> create_app constructs the REAL BotRunner executing root/main.py
    app = create_app(repo_root=root, python_executable=sys.executable, heartbeat_s=5.0)

    with TestClient(app, base_url=BASE_URL) as client:
        with client.websocket_connect("ws://127.0.0.1:8765/ws/live") as ws:
            initial = ws.receive_json()
            assert initial["type"] == "snapshot"
            assert initial["status"]["running"] is False
            assert initial["status"]["runner_available"] is True

            start_resp = client.post(
                "/api/run/start",
                json={
                    "mode": "builder",
                    "live": False,
                    "loop": False,
                    "auto_nav": True,
                    "debug_out": "debug_out/e2e_bb_session",
                    "bb_max_stage": 2,
                },
            )
            assert start_resp.status_code == 200, start_resp.text
            started_body = start_resp.json()
            assert started_body["running"] is True
            assert started_body["mode"] == "builder"
            assert started_body["live"] is False

            events: list[dict[str, Any]] = []
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                events.append(msg)
                if msg.get("type") == "exit":
                    break

            event_types = {e["type"] for e in events}
            assert {"log", "state", "overlay", "cycle_json", "exit"} <= event_types

            observed_states = [e["state"] for e in events if e["type"] == "state"]
            for expected_state in ("HOME", "MATCHING", "SCOUTING", "AUTO_SWAP", "PLANNING", "ATTACKING", "RESULT"):
                assert expected_state in observed_states, f"Missing state {expected_state} in {observed_states}"

            swap_state_evt = next(e for e in events if e["type"] == "state" and e["state"] == "AUTO_SWAP")
            assert "Swap BB" in (swap_state_evt.get("last_swap_summary") or "")
            assert any(
                e.get("banner_detected") is True or (e.get("status") or {}).get("banner_detected") is True
                for e in events
                if e["type"] == "state"
            )

            overlay_evt = next(e for e in events if e["type"] == "overlay")
            assert overlay_evt["latest_overlay"] == "e2e_bb_session/bb_stage1_overlay_qa0001.png"
            assert "\\" not in overlay_evt["latest_overlay"]
            assert overlay_evt["path_rel"] == "e2e_bb_session/bb_stage1_overlay_qa0001.png"

            cycle_evt = next(e for e in events if e["type"] == "cycle_json")
            assert cycle_evt["latest_cycle_json"] == "e2e_bb_session/bb_cycle_qa0001.json"
            assert "\\" not in cycle_evt["latest_cycle_json"]

            exit_evt = next(e for e in events if e["type"] == "exit")
            assert exit_evt["exit_code"] == 0
            assert exit_evt["status"]["running"] is False
            assert exit_evt["status"]["latest_overlay"] == "e2e_bb_session/bb_stage1_overlay_qa0001.png"

        # Verify post-run REST status, logs, overlay image serving, and history scan
        final_status = client.get("/api/run/status").json()
        assert final_status["running"] is False
        assert final_status["state"] == "IDLE"
        assert final_status["exit_code"] == 0
        assert final_status["banner_detected"] is True
        assert "Swap BB" in (final_status["last_swap_summary"] or "")
        assert final_status["latest_overlay_rel"] == "e2e_bb_session/bb_stage1_overlay_qa0001.png"

        logs_resp = client.get("/api/run/logs", params={"limit": 50}).json()
        assert logs_resp["count"] >= 7
        assert any("STAGE_1_ATTACKING" in entry["message"] for entry in logs_resp["logs"])

        img_resp = client.get(
            "/api/debug-out/image",
            params={"path": final_status["latest_overlay_rel"]},
        )
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/png"

        hist_resp = client.get("/api/history", params={"session": "e2e_bb_session"}).json()
        assert hist_resp["total_items"] == 1
        assert hist_resp["items"][0]["stars"] == 3
        assert hist_resp["items"][0]["swaps_executed"] is True


def test_e2e_real_bot_runner_double_start_409_and_emergency_stop_under_3s(tmp_path: Path) -> None:
    root = _setup_workspace(tmp_path)
    app = create_app(repo_root=root, python_executable=sys.executable, heartbeat_s=5.0)

    with TestClient(app, base_url=BASE_URL) as client:
        with client.websocket_connect("ws://127.0.0.1:8765/ws/live") as ws:
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"

            # Start continuous loop subprocess
            r1 = client.post(
                "/api/run/start",
                json={"mode": "builder", "live": False, "loop": True, "debug_out": "debug_out/e2e_loop"},
            )
            assert r1.status_code == 200
            assert r1.json()["running"] is True
            assert isinstance(r1.json()["pid"], int)

            # Wait until subprocess prints its readiness state over WebSocket
            ready_deadline = time.monotonic() + 5.0
            saw_running_event = False
            while time.monotonic() < ready_deadline:
                evt = ws.receive_json()
                if evt.get("type") in ("log", "state"):
                    saw_running_event = True
                    break
            assert saw_running_event

            # Double-start while running -> MUST return HTTP 409 Conflict
            r_conflict = client.post("/api/run/start", json={"mode": "builder", "live": False})
            assert r_conflict.status_code == 409

            # Emergency Stop -> MUST terminate cleanly in < 3.0s and return running: False
            t0 = time.perf_counter()
            r_stop = client.post("/api/run/stop", json={"timeout_s": 2.5})
            elapsed_s = time.perf_counter() - t0

            assert r_stop.status_code == 200
            assert elapsed_s < 3.0, f"Emergency stop terlalu lambat: {elapsed_s:.2f}s"
            stop_body = r_stop.json()
            assert stop_body["running"] is False
            assert stop_body["state"] == "IDLE"

            # Drain WS until exit event confirms subprocess teardown
            saw_exit = False
            drain_deadline = time.monotonic() + 3.0
            while time.monotonic() < drain_deadline:
                evt = ws.receive_json()
                if evt.get("type") == "exit":
                    saw_exit = True
                    assert evt["status"]["running"] is False
                    break
            assert saw_exit

        assert client.get("/api/run/status").json()["running"] is False


# ---------- 4. Battle History, Detail & Debug Image Serving ----------

def test_history_synthetic_hv_bb_corrupt_skip_detail_and_images(tmp_path: Path) -> None:
    root = _setup_workspace(tmp_path)
    dbg = root / "debug_out"
    png_bytes = _make_png_bytes()

    # Builder Base session with 2 valid cycles + 1 corrupt JSON + 1 empty JSON
    bb_dir = dbg / "bb_session_alpha"
    bb_dir.mkdir(parents=True)
    bb_overlay = bb_dir / "bb_stage2_overlay_1001.png"
    bb_overlay.write_bytes(png_bytes)
    (bb_dir / "bb_cycle_1001.json").write_text(
        json.dumps(
            {
                "timestamp": "2026-12-07T08:00:00+00:00",
                "mode": "builder",
                "dry_run": False,
                "status": "completed",
                "stages_played": 2,
                "stage_1_action_count": 7,
                "stage_1_actions": [{"t_ms": 0, "unit": "boxer_giant", "action": "deploy", "pos": [640, 420]}],
                "stage_2_action_count": 5,
                "stage_2_actions": [{"t_ms": 500, "unit": "cannon_cart", "action": "deploy", "pos": [820, 510]}],
                "stage_2_overlay": str(bb_overlay.resolve()),
                "banner_detected": True,
                "timing": {"time_to_first_action": 4.0, "total": 95.0},
                "outcome": {"stars": 5, "destruction_pct": 172},
                "stage_1_swaps": {"executed": True, "swaps": [{"from_unit": "a", "to_unit": "b"}]},
                "fallback_reasons": [],
            }
        ),
        encoding="utf-8",
    )
    (bb_dir / "bb_cycle_1002_corrupt.json").write_text("{broken json!!!", encoding="utf-8")
    (bb_dir / "bb_cycle_1003_empty.json").write_text("", encoding="utf-8")

    # Home Village session with 1 valid cycle + 1 wrong-shape JSON array
    hv_dir = dbg / "hv_session_beta"
    hv_dir.mkdir(parents=True)
    (hv_dir / "battle_plan_overlay.png").write_bytes(png_bytes)
    (hv_dir / "cycle_2001.json").write_text(
        json.dumps(
            {
                "timestamp": "2026-12-07T09:00:00+00:00",
                "dry_run": False,
                "status": "completed",
                "action_count": 14,
                "fallback_reason": "timeout LLM",
                "banner_detected": False,
                "timing": {"time_to_first_action": 6.0, "total": 120.0},
                "outcome": {"stars": 2, "destruction_pct": 78},
            }
        ),
        encoding="utf-8",
    )
    (hv_dir / "cycle_2002_wrong_shape.json").write_text('["not", "a", "dict"]', encoding="utf-8")

    app = create_app(repo_root=root, python_executable=sys.executable)
    with TestClient(app, base_url=BASE_URL) as client:
        # Corrupt / malformed files MUST be skipped cleanly without HTTP 500
        hist = client.get("/api/history")
        assert hist.status_code == 200
        body = hist.json()
        assert body["total_items"] == 2
        assert [it["mode"] for it in body["items"]] == ["home", "builder"]

        kpis = body["kpis"]
        assert kpis["total_matches"] == 2
        assert kpis["hv_count"] == 1 and kpis["bb_count"] == 1
        assert kpis["win_rate"] == 100.0
        assert kpis["auto_swaps_executed"] == 1
        assert kpis["llm_rate_pct"] == 50.0
        assert kpis["avg_time_to_first_action_s"] == pytest.approx(5.0)

        # Mode filtering
        only_bb = client.get("/api/history", params={"mode": "builder"}).json()
        assert only_bb["total_items"] == 1 and only_bb["items"][0]["id"] == "bb_session_alpha/bb_cycle_1001"

        # History detail on valid JSON vs corrupt JSON vs missing JSON
        detail = client.get("/api/history/detail", params={"path": "bb_session_alpha/bb_cycle_1001.json"})
        assert detail.status_code == 200
        detail_payload = detail.json()
        assert detail_payload["path"] == "bb_session_alpha/bb_cycle_1001.json"
        raw_cycle = detail_payload["data"]
        assert raw_cycle["outcome"]["stars"] == 5
        assert len(raw_cycle["stage_1_actions"]) == 1
        assert raw_cycle["stage_1_swaps"]["executed"] is True

        corrupt_detail = client.get(
            "/api/history/detail", params={"path": "bb_session_alpha/bb_cycle_1002_corrupt.json"}
        )
        assert corrupt_detail.status_code == 422

        missing_detail = client.get("/api/history/detail", params={"path": "bb_session_alpha/missing.json"})
        assert missing_detail.status_code == 404

        # Debug image serving for both HV and BB overlays
        for rel_img in (
            "bb_session_alpha/bb_stage2_overlay_1001.png",
            "hv_session_beta/battle_plan_overlay.png",
        ):
            img_r = client.get("/api/debug-out/image", params={"path": rel_img})
            assert img_r.status_code == 200
            assert img_r.headers["content-type"] == "image/png"
            assert img_r.content == png_bytes


def test_history_readonly_local_debug_out_if_present() -> None:
    local_debug = REAL_REPO_ROOT / "debug_out"
    if not local_debug.is_dir():
        pytest.skip("debug_out lokal tidak ada di worktree ini")
    scanner = HistoryScanner(local_debug)
    result = scanner.scan(limit=25)
    assert isinstance(result["sessions"], list)
    assert isinstance(result["items"], list)
    assert "total_matches" in result["kpis"]


# ---------- 5. Strategy Memory (GET, Recalibrate, Reset + .bak) ----------

def test_memory_get_recalibrate_and_reset_creates_backup(tmp_path: Path) -> None:
    root = _setup_workspace(tmp_path)
    mem_file = root / "debug_out" / "strategy_memory.json"
    raw_memory = {
        "version": 1,
        "episodes": [
            {
                "timestamp": "2026-12-06T01:00:00+00:00",
                "mode": "builder",
                "stage": 1,
                "army_signature": "boxer_giant:6,cannon_cart:6",
                "army_units": ["boxer_giant", "cannon_cart"],
                "base_signature": "bh=BuilderHall,crusher=BL,def=8",
                "entry_sides": ["TR", "BR"],
                "spread_style": "two_side_funnel",
                "abilities_used": ["battle_machine"],
                "spells_used": [],
                "stars": 6,
                "destruction_pct": 200,
                "stages_played": 2,
                "fallback": False,
                "repairs": 0,
                "score": 0.40,  # intentionally stale score so recalibrate() updates it to 1.0
                "lesson": "MIXED: stale score before recalibration",
            },
            {
                "timestamp": "2026-12-06T02:00:00+00:00",
                "mode": "home",
                "stage": 1,
                "army_signature": "balloon:24,minion:10",
                "army_units": ["balloon", "minion"],
                "base_signature": "th=TownHall11,ad=4,def=12,core=center",
                "entry_sides": ["TL"],
                "spread_style": "single_point",
                "abilities_used": [],
                "spells_used": ["rage"],
                "stars": 0,
                "destruction_pct": 28,
                "stages_played": 1,
                "fallback": True,
                "repairs": 0,
                "score": 0.14,
                "lesson": "AVOID: single_point balloon di sisi TL hanya 28%",
            },
        ],
    }
    mem_file.write_text(json.dumps(raw_memory, indent=2), encoding="utf-8")

    initial_disk_bytes = mem_file.read_bytes()
    app = create_app(repo_root=root, python_executable=sys.executable, memory_path=mem_file)
    with TestClient(app, base_url=BASE_URL) as client:
        # 1. GET /api/memory before recalibration (strictly read-only: does not mutate file on disk)
        m1 = client.get("/api/memory")
        assert m1.status_code == 200
        assert mem_file.read_bytes() == initial_disk_bytes
        b1 = m1.json()
        assert b1["total"] == 2
        assert len(b1["episodes"]) == 2
        bb_ep_before = next(e for e in b1["episodes"] if e["mode"] == "builder")
        assert bb_ep_before["army_units"] == ["boxer_giant", "cannon_cart"]
        assert bb_ep_before["spread_style"] == "two_side_funnel"
        assert bb_ep_before["entry_sides"] == ["TR", "BR"]

        # 2. POST /api/memory/recalibrate fixes the stale 6-star BB score -> PROVEN (and is idempotent)
        recal = client.post("/api/memory/recalibrate")
        assert recal.status_code == 200
        assert recal.json() == {"changed": 1, "total": 2}
        assert client.post("/api/memory/recalibrate").json() == {"changed": 0, "total": 2}

        proven = client.get("/api/memory", params={"mode": "builder", "verdict": "PROVEN"}).json()
        assert len(proven["episodes"]) == 1
        assert proven["episodes"][0]["score"] >= 0.95
        assert proven["best_style"] == "two_side_funnel"

        pre_reset_bytes = mem_file.read_bytes()

        # 3. POST /api/memory/reset with confirmation creates .bak backup and clears episodes
        rst = client.post("/api/memory/reset", json={"confirm": "RESET"})
        assert rst.status_code == 200
        rst_body = rst.json()
        assert rst_body["ok"] is True
        assert rst_body["backup"] == "strategy_memory.json.bak"
        assert rst_body["total"] == 0

        bak_path = mem_file.with_name("strategy_memory.json.bak")
        assert bak_path.is_file()
        assert bak_path.read_bytes() == pre_reset_bytes
        assert json.loads(mem_file.read_text(encoding="utf-8"))["episodes"] == []
        assert client.get("/api/memory").json()["total"] == 0


# ---------- 6. Configuration (.env) & Test LLM Connection ----------

def test_config_get_put_and_test_llm_endpoint(tmp_path: Path) -> None:
    root = _setup_workspace(tmp_path)
    captured_requests: list[tuple[str, str | None]] = []

    def mock_llm_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append((str(request.url), request.headers.get("authorization")))
        return httpx.Response(
            200,
            json={"data": [{"id": "cx/gpt-5.4"}, {"id": "cx/gemini-pro"}]},
        )

    real_pinger = functools.partial(ping_llm, transport=httpx.MockTransport(mock_llm_handler))
    app = create_app(repo_root=root, python_executable=sys.executable, llm_pinger=real_pinger)

    with TestClient(app, base_url=BASE_URL) as client:
        # GET /api/config
        cfg_r = client.get("/api/config")
        assert cfg_r.status_code == 200
        cfg = cfg_r.json()
        assert cfg["llm_base_url"] == "http://127.0.0.1:20128/v1"
        assert cfg["llm_model"] == "cx/gpt-5.4"
        assert cfg["api_key_set"] is True
        assert MASK in cfg["api_key_masked"]
        assert "defaults" in cfg
        assert cfg["min_gold"] == 200000
        assert cfg["min_elixir"] == 200000
        assert cfg["min_dark_elixir"] == 1500
        assert cfg["max_skips"] == 20

        # PUT /api/config updates fields atomically while preserving comments & unmanaged keys
        put_r = client.put(
            "/api/config",
            json={
                "llm_model": "cx/gemini-pro",
                "llm_timeout_s": 45,
                "llm_reasoning_effort": "none",
                "min_gold": 350000,
                "max_skips": 25,
            },
        )
        assert put_r.status_code == 200, put_r.text
        assert put_r.json()["config"]["min_gold"] == 350000
        assert put_r.json()["config"]["max_skips"] == 25
        env_text = (root / ".env").read_text(encoding="utf-8")
        assert "# QA temporary env" in env_text
        assert "CUSTOM_UNMANAGED=preserve_value" in env_text
        assert "LLM_MODEL=cx/gemini-pro" in env_text
        assert "LLM_TIMEOUT_S=45" in env_text
        assert "LLM_REASONING_EFFORT=none" in env_text
        assert "COCBOT_MIN_GOLD=350000" in env_text
        assert "COCBOT_MAX_SKIPS=25" in env_text
        assert f"LLM_API_KEY={TEST_API_KEY}" in env_text

        # POST /api/config/test-llm uses stored key when api_key is omitted/masked and accepts llm_* aliases
        ping_r = client.post("/api/config/test-llm", json={})
        assert ping_r.status_code == 200
        ping_body = ping_r.json()
        assert ping_body["online"] is True
        assert ping_body["models"] == ["cx/gpt-5.4", "cx/gemini-pro"]
        assert ping_body["model"] == "cx/gemini-pro"
        assert ping_body["model_available"] is True
        assert isinstance(ping_body["latency_ms"], (int, float))
        assert captured_requests[-1] == (
            "http://127.0.0.1:20128/v1/models",
            f"Bearer {TEST_API_KEY}",
        )
        assert TEST_API_KEY not in ping_r.text

        ping_alias_r = client.post(
            "/api/config/test-llm",
            json={
                "llm_base_url": "http://127.0.0.1:20999/v1",
                "llm_model": "cx/gpt-5.4",
                "llm_api_key": "sk-override-temp-key-7777",
            },
        )
        assert ping_alias_r.status_code == 200
        assert captured_requests[-1] == (
            "http://127.0.0.1:20999/v1/models",
            "Bearer sk-override-temp-key-7777",
        )
        assert "sk-override-temp-key-7777" not in ping_alias_r.text
