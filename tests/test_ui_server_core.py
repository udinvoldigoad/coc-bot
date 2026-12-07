"""Backend core tests for the web command center (T64). No phone is touched:
runner, ADB and LLM are fakes; screenshots come from `core.fakes.FakeDevice`."""

from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from core.fakes import FakeDevice
from ui import __main__ as launcher
from ui.server import UnavailableRunner, create_app
from ui.services import preflight
from ui.services.config_store import MASK, ConfigStore, ConfigValidationError, mask_api_key, parse_env_text
from ui.services.history import UnsafePathError, resolve_safe_path
from ui.services.preflight import ScreenshotMirror, check_adb, parse_adb_devices, ping_llm

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SECRET_KEY = "sk-test-secret-key-1234567890abcd"
BASE_URL = "http://127.0.0.1:8765"


# ---------- fakes ----------

class FakeRunner:
    def __init__(self) -> None:
        self.on_event = None
        self.started: list = []
        self.stopped = 0
        self.running = False
        self.latest_overlay: str | None = None
        self.logs = [{"ts": "2026-12-07T00:00:00+00:00", "level": "INFO", "message": f"line {i}"} for i in range(5)]

    def status(self) -> dict:
        return {
            "running": self.running, "pid": 4242 if self.running else None,
            "state": "running" if self.running else "idle", "mode": "builder", "live": False,
            "started_at": None, "debug_out": "debug_out/ui_test", "latest_overlay": self.latest_overlay,
            "latest_cycle_json": None, "banner_detected": False, "last_swap_summary": None,
            "exit_code": None, "config": None,
        }

    def start(self, config) -> dict:
        if config.live and config.live_confirm != "ya":
            raise ValueError("live butuh ya")
        if config.debug_out == "debug_out/runner_rejects":
            raise ValueError("debug_out ditolak runner")
        if self.running:
            raise RuntimeError("bot sudah berjalan")
        self.started.append(config)
        self.running = True
        return self.status()

    def stop(self, timeout_s: float = 5.0) -> dict:
        self.stopped += 1
        self.running = False
        return self.status()

    def get_logs(self, limit: int = 300) -> list[dict]:
        return self.logs[-limit:]


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _bb_cycle(ts: str, *, stars, pct, fallback=None, swaps=0, executed=False, overlay=None, dry_run=False):
    return {
        "timestamp": ts, "mode": "builder", "run_mode": "live", "dry_run": dry_run, "status": "completed",
        "stages_played": 1, "timing": {"time_to_first_action": 4.0, "total": 100.0},
        "stage_1_action_count": 10, "stage_2_action_count": 0, "banner_detected": True,
        "stage_1_overlay": overlay, "outcome": {"stars": stars, "destruction_pct": pct},
        "stage_1_swaps": {"swaps": [{"from_unit": "a", "to_unit": "b"}] * swaps, "executed": executed},
        "fallback_reasons": [fallback], "error": None,
    }


def _episode(score: float, lesson: str, ts: str) -> dict:
    return {
        "timestamp": ts, "mode": "home", "stage": 1, "army_signature": "barbarian:10",
        "army_units": ["barbarian"], "base_signature": "th=TownHall10", "entry_sides": ["TL"],
        "spread_style": "two_side_funnel", "abilities_used": [], "spells_used": [], "stars": 2,
        "destruction_pct": 70, "stages_played": 1, "fallback": False, "repairs": 0, "score": score,
        "lesson": lesson,
    }


# ---------- fixtures ----------

@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    dbg = root / "debug_out"
    bb = dbg / "bb_pro_live_3"
    hv = dbg / "farm_live"
    bb.mkdir(parents=True)
    hv.mkdir(parents=True)
    overlay = bb / "bb_stage1_overlay_aaaa1111.png"
    shutil.copyfile(FIXTURES / "bases" / "base_001.png", overlay)
    shutil.copyfile(FIXTURES / "bases" / "base_001.png", hv / "battle_plan_overlay.png")
    (bb / "bb_cycle_aaaa1111.json").write_text(json.dumps(_bb_cycle(
        "2026-12-07T05:00:00+00:00", stars=2, pct=80, swaps=1, executed=True, overlay=str(overlay.resolve()))))
    (bb / "bb_cycle_bbbb2222.json").write_text(json.dumps(_bb_cycle(
        "2026-12-07T06:00:00+00:00", stars=0, pct=40, fallback="request LLM gagal",
        overlay=r"C:\\other\\machine\\debug_out\\bb_pro_live_3\\bb_stage1_overlay_aaaa1111.png")))
    (bb / "bb_cycle_cccc3333.json").write_text("{ korup")
    (hv / "cycle_dddd4444.json").write_text(json.dumps({
        "timestamp": "2026-12-05T14:00:00+00:00", "dry_run": False, "status": "completed", "mode": "live",
        "timing": {"time_to_first_action": 10.0, "total": 150.0}, "action_count": 12,
        "fallback_reason": None, "banner_detected": False, "outcome": {"stars": 1, "destruction_pct": 55},
    }))
    (hv / "cycle_eeee5555.json").write_text("[1, 2, 3]")  # valid JSON, wrong shape
    (root / ".env").write_text(
        "# cocbot env\nOTHER_KEY=keep-me\nLLM_BASE_URL=http://127.0.0.1:20128/v1\n"
        f"LLM_API_KEY={SECRET_KEY}\nLLM_MODEL=cocbot\n", encoding="utf-8")
    (tmp_path / "secret.json").write_text('{"secret": true}')
    shutil.copyfile(FIXTURES / "bases" / "base_001.png", tmp_path / "secret.png")
    return root


class Harness:
    def __init__(self, repo: Path, runner=None, **kwargs) -> None:
        self.repo = repo
        self.runner = runner if runner is not None else FakeRunner()
        self.clock = FakeClock()
        self.devices: list[FakeDevice] = []
        self.device_fail = False
        self.ping_calls: list[tuple] = []
        self.adb_calls: list[dict] = []

        def device_factory(serial):
            if self.device_fail:
                raise RuntimeError("no device")
            dev = FakeDevice(screen_size=(2400, 1080))
            self.devices.append(dev)
            return dev

        def fake_ping(base_url, api_key="", model=""):
            self.ping_calls.append((base_url, api_key, model))
            return {"online": True, "base_url": base_url, "model": model, "latency_ms": 12.5,
                    "models_count": 2, "models": ["cocbot", "other"], "model_available": True, "error": None}

        def fake_adb(serial=None):
            self.adb_calls.append({"serial": serial})
            return {"status": "ready", "serial": "FAKE", "devices": [], "width": 2400, "height": 1080,
                    "orientation": "landscape", "error": None}

        self.mirror = ScreenshotMirror(device_factory, clock=self.clock)
        kwargs.setdefault("static_dir", repo / "ui" / "static")
        self.app = create_app(
            repo_root=repo, runner=self.runner, adb_checker=fake_adb, llm_pinger=fake_ping,
            calibration_fn=lambda root: {"bb_ui": True, "bb_swap": True}, screenshot_mirror=self.mirror,
            heartbeat_s=0.3, **kwargs)
        self.client = TestClient(self.app, base_url=BASE_URL)


@pytest.fixture
def h(repo: Path) -> Harness:
    return Harness(repo)


# ---------- health & security guard ----------

def test_health(h: Harness):
    r = h.client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and body["version"] == "1.0.0"
    assert Path(body["repo_root"]) == h.repo.resolve()


def test_non_loopback_host_rejected(h: Harness):
    evil = TestClient(h.app, base_url="http://evil.example:8765")
    assert evil.get("/api/health").status_code == 403
    assert TestClient(h.app, base_url="http://localhost:8765").get("/api/health").status_code == 200


def test_cross_origin_requests_rejected(h: Harness):
    r = h.client.post("/api/run/stop", headers={"Origin": "http://evil.example"})
    assert r.status_code == 403
    assert h.runner.stopped == 0
    assert h.client.get("/api/config", headers={"Origin": "null"}).status_code == 403
    ok = h.client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert ok.status_code == 200
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_preflight_only_loopback(h: Harness):
    good = h.client.options("/api/run/start", headers={
        "Origin": "http://127.0.0.1:5173", "Access-Control-Request-Method": "POST"})
    assert good.status_code == 200
    assert good.headers["access-control-allow-origin"] == "http://127.0.0.1:5173"
    bad = h.client.options("/api/run/start", headers={
        "Origin": "https://127.0.0.1.evil.example", "Access-Control-Request-Method": "POST"})
    assert bad.status_code == 403


def test_launcher_hard_locked_to_loopback():
    assert launcher.HOST == "127.0.0.1"
    assert launcher.parse_args([]).port == 8765
    args = launcher.parse_args(["--port", "9000", "--no-browser"])
    assert args.port == 9000 and args.no_browser
    with pytest.raises(SystemExit):
        launcher.parse_args(["--host", "0.0.0.0"])


# ---------- run control & live safety gate ----------

@pytest.mark.parametrize("confirm", ["", "YA", "yes", " ya", "ya "])
def test_live_requires_exact_ya(h: Harness, confirm: str):
    r = h.client.post("/api/run/start", json={"mode": "builder", "live": True, "live_confirm": confirm})
    assert r.status_code == 400
    assert '"ya"' in r.json()["detail"]
    assert h.runner.started == []


def test_live_start_with_ya_and_dry_run(h: Harness):
    r = h.client.post("/api/run/start", json={"mode": "home", "live": True, "live_confirm": "ya",
                                              "loop": True, "min_gold": 200000, "bb_max_stage": 1})
    assert r.status_code == 200, r.text
    cfg = h.runner.started[0]
    assert (cfg.mode, cfg.live, cfg.live_confirm, cfg.loop, cfg.min_gold, cfg.bb_max_stage) == \
        ("home", True, "ya", True, 200000, 1)
    assert h.client.post("/api/run/start", json={}).status_code == 409  # already running
    stop = h.client.post("/api/run/stop")
    assert stop.status_code == 200 and stop.json()["running"] is False
    r = h.client.post("/api/run/start", json={})
    assert r.status_code == 200
    assert h.runner.started[-1].live is False and h.runner.started[-1].mode == "builder"


@pytest.mark.parametrize("debug_out", ["../outside", "C:/Windows/Temp", "/etc/x", "debug_out/../../x"])
def test_run_start_rejects_unsafe_debug_out(h: Harness, debug_out: str):
    r = h.client.post("/api/run/start", json={"debug_out": debug_out})
    assert r.status_code == 400
    assert h.runner.started == []


def test_run_start_maps_runner_value_error_and_validation(h: Harness):
    assert h.client.post("/api/run/start", json={"debug_out": "debug_out/runner_rejects"}).status_code == 400
    assert h.client.post("/api/run/start", json={"mode": "war"}).status_code == 422
    assert h.client.post("/api/run/start", json={"bb_max_stage": 3}).status_code == 422


def test_run_status_and_logs(h: Harness):
    h.runner.latest_overlay = str(h.repo / "debug_out" / "bb_pro_live_3" / "bb_stage1_overlay_aaaa1111.png")
    st = h.client.get("/api/run/status").json()
    assert st["running"] is False and st["runner_available"] is True
    assert st["latest_overlay_rel"] == "bb_pro_live_3/bb_stage1_overlay_aaaa1111.png"
    logs = h.client.get("/api/run/logs", params={"limit": 2}).json()
    assert logs["count"] == 2 and logs["logs"][-1]["message"] == "line 4"
    assert h.client.get("/api/run/logs", params={"limit": 0}).status_code == 422


def test_unavailable_runner_returns_503(repo: Path):
    hh = Harness(repo, runner=UnavailableRunner("runner.py belum ada"))
    assert hh.client.get("/api/run/status").json()["state"] == "unavailable"
    assert hh.client.post("/api/run/start", json={}).status_code == 503
    assert hh.client.get("/api/run/logs").json()["logs"] == []


# ---------- websocket ----------

def test_ws_snapshot_events_and_heartbeat(h: Harness):
    with h.client:  # run lifespan -> hub bound to the server loop
        assert callable(h.runner.on_event)
        with h.client.websocket_connect("ws://127.0.0.1:8765/ws/live") as ws:
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"
            assert snap["status"]["state"] == "idle"
            assert len(snap["logs"]) == 5
            t = threading.Thread(target=h.runner.on_event, args=({"type": "log", "level": "INFO", "message": "dari thread"},))
            t.start()
            t.join()
            evt = ws.receive_json()
            assert evt == {"type": "log", "level": "INFO", "message": "dari thread"}
            overlay = str(h.repo / "debug_out" / "bb_pro_live_3" / "bb_stage1_overlay_aaaa1111.png")
            h.runner.on_event({"type": "overlay", "path": overlay})
            evt = ws.receive_json()
            assert evt["type"] == "overlay" and evt["path_rel"] == "bb_pro_live_3/bb_stage1_overlay_aaaa1111.png"
            ws.send_text("ping")
            assert ws.receive_json()["type"] == "pong"
            assert ws.receive_json()["type"] == "ping"  # heartbeat (0.3 s in tests)


def test_ws_rejects_foreign_origin(h: Harness):
    with pytest.raises(WebSocketDisconnect) as exc:
        with h.client.websocket_connect("ws://127.0.0.1:8765/ws/live", headers={"Origin": "http://evil.example"}) as ws:
            ws.receive_json()
    assert exc.value.code == 1008


# ---------- config / .env ----------

def test_config_get_never_returns_raw_key(h: Harness):
    r = h.client.get("/api/config")
    assert r.status_code == 200
    assert SECRET_KEY not in r.text
    assert SECRET_KEY[3:-4] not in r.text
    body = r.json()
    assert body["api_key_set"] is True
    assert body["api_key_masked"] == f"sk-{MASK}abcd"
    assert body["llm_model"] == "cocbot"
    assert "llm_api_key" not in body
    assert body["defaults"]["cocbot_max_skips"] >= 0


def test_config_put_keeps_key_when_masked_or_empty(h: Harness):
    masked = h.client.get("/api/config").json()["api_key_masked"]
    r = h.client.put("/api/config", json={"llm_api_key": masked, "llm_model": "cocbot-pro", "cocbot_min_gold": "250000"})
    assert r.status_code == 200, r.text
    assert set(r.json()["changed"]) == {"llm_model", "cocbot_min_gold"}
    assert SECRET_KEY not in r.text
    r = h.client.put("/api/config", json={"llm_api_key": "", "llm_timeout_s": 20})
    assert r.status_code == 200
    env = (h.repo / ".env").read_text(encoding="utf-8")
    assert f"LLM_API_KEY={SECRET_KEY}" in env
    assert "LLM_MODEL=cocbot-pro" in env and "COCBOT_MIN_GOLD=250000" in env and "LLM_TIMEOUT_S=20" in env
    assert env.startswith("# cocbot env\n") and "OTHER_KEY=keep-me" in env
    assert [p.name for p in h.repo.iterdir() if p.name.endswith(".tmp")] == []


def test_config_put_new_key_and_rejects_bad_values(h: Harness):
    r = h.client.put("/api/config", json={"llm_api_key": "sk-brand-new-key-0000009999"})
    assert r.status_code == 200
    assert r.json()["config"]["api_key_masked"] == f"sk-{MASK}9999"
    assert "LLM_API_KEY=sk-brand-new-key-0000009999" in (h.repo / ".env").read_text(encoding="utf-8")
    before = (h.repo / ".env").read_text(encoding="utf-8")
    for bad in ({"llm_timeout_s": "abc"}, {"llm_base_url": "ftp://x"}, {"cocbot_min_gold": "-5"},
                {"llm_model": "x\nLLM_API_KEY=evil"}, {"llm_reasoning_effort": "turbo"}):
        assert h.client.put("/api/config", json=bad).status_code == 400, bad
    assert (h.repo / ".env").read_text(encoding="utf-8") == before


def test_config_store_creates_env_and_quotes(tmp_path: Path):
    store = ConfigStore(tmp_path / ".env", environ={})
    assert store.public_view()["api_key_set"] is False
    assert store.update({"LLM_MODEL": "model with space #1", "LLM_API_KEY": MASK}) == ["LLM_MODEL"]
    assert parse_env_text((tmp_path / ".env").read_text())["LLM_MODEL"] == "model with space #1"
    assert "LLM_API_KEY" not in (tmp_path / ".env").read_text()
    with pytest.raises(ConfigValidationError):
        store.update({"PATH": "C:/evil"})
    assert mask_api_key("") == "" and mask_api_key("abc") == MASK
    assert "short123"[:-2] not in mask_api_key("short123")


def test_config_test_llm_uses_stored_key_for_masked(h: Harness):
    r = h.client.post("/api/config/test-llm", json={"api_key": f"sk-{MASK}abcd", "model": "m2"})
    assert r.status_code == 200
    assert h.ping_calls[-1] == ("http://127.0.0.1:20128/v1", SECRET_KEY, "m2")
    assert SECRET_KEY not in r.text
    body = r.json()
    assert body["online"] is True and body["models"] == ["cocbot", "other"] and body["latency_ms"] == 12.5
    h.client.post("/api/config/test-llm", json={"base_url": "http://localhost:1/v1", "api_key": "sk-other"})
    assert h.ping_calls[-1] == ("http://localhost:1/v1", "sk-other", "cocbot")
    assert h.client.post("/api/config/test-llm").status_code == 200


# ---------- LLM ping (httpx mock, no network) ----------

def test_ping_llm_online_and_offline():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"data": [{"id": "cocbot"}, {"id": "gpt-x"}]})

    res = ping_llm("http://127.0.0.1:20128/v1/", "sk-k", "cocbot", transport=httpx.MockTransport(handler))
    assert res["online"] is True and res["models_count"] == 2 and res["model_available"] is True
    assert seen == {"auth": "Bearer sk-k", "url": "http://127.0.0.1:20128/v1/models"}
    assert isinstance(res["latency_ms"], float)

    def down(request):
        raise httpx.ConnectError("refused", request=request)

    res = ping_llm("http://127.0.0.1:20128/v1", "sk-secret-zzz", "m", transport=httpx.MockTransport(down))
    assert res["online"] is False and "ConnectError" in res["error"] and "sk-secret-zzz" not in json.dumps(res)
    res = ping_llm("http://x/v1", "k", transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    assert res["online"] is False and "401" in res["error"]
    assert ping_llm("", "k")["error"]


# ---------- preflight / ADB (read-only) ----------

class _Proc:
    def __init__(self, out: str) -> None:
        self.stdout = out.encode()
        self.stderr = b""
        self.returncode = 0


class _SizeOnlyDevice:
    """Has ONLY screen_size: any tap/swipe attempt would raise AttributeError."""

    def __init__(self, size):
        self.size = size

    def screen_size(self):
        return self.size


def test_check_adb_statuses():
    listing = "List of devices attached\nR58N123 device product:a52 model:SM_A525F transport_id:3\n\n"
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        assert kw["timeout"] == 4.0
        return _Proc(listing)

    which = lambda name: "adb"
    res = check_adb(run=run, which=which, device_factory=lambda s: _SizeOnlyDevice((2400, 1080)))
    assert res["status"] == "ready" and res["serial"] == "R58N123" and res["orientation"] == "landscape"
    assert calls == [["adb", "devices", "-l"]]
    res = check_adb(run=run, which=which, device_factory=lambda s: _SizeOnlyDevice((1080, 2400)))
    assert res["status"] == "portrait" and res["error"] == "Buka Clash of Clans dulu"
    assert check_adb(which=lambda n: None)["status"] == "adb_missing"
    empty = check_adb(run=lambda c, **k: _Proc("List of devices attached\n\n"), which=which)
    assert empty["status"] == "disconnected"

    def timeout(cmd, **kw):
        raise preflight.subprocess.TimeoutExpired(cmd, 4.0)

    assert check_adb(run=timeout, which=which)["status"] == "disconnected"
    devs = parse_adb_devices("List of devices attached\nemulator-5554 unauthorized transport_id:1\n")
    assert devs[0]["state"] == "unauthorized"
    unauth = check_adb(run=lambda c, **k: _Proc("List of devices attached\nX unauthorized\n"), which=which)
    assert unauth["status"] == "disconnected" and "unauthorized" in unauth["error"]


def test_preflight_endpoint(h: Harness):
    r = h.client.get("/api/preflight")
    assert r.status_code == 200
    body = r.json()
    assert body["adb"]["status"] == "ready"
    assert body["llm"]["online"] is True and "models" not in body["llm"]
    assert body["calibration"]["bb_ui"] is True
    assert body["ready"] is True
    assert h.ping_calls[-1][1] == SECRET_KEY and SECRET_KEY not in r.text


def test_calibration_status_real_modules(repo: Path):
    cal = preflight.calibration_status(Path(__file__).resolve().parent.parent)
    for key in ("hv_ui", "bb_ui", "bb_swap", "bb_swap_targets", "bb_buildings_count",
                "hv_buildings_count", "uiautomator2_installed", "notification_guard"):
        assert key in cal
    assert isinstance(cal["bb_ui"], bool) and isinstance(cal["bb_buildings_count"], int)
    assert cal["notification_guard"] is True


# ---------- screenshot mirror ----------

def test_screenshot_jpeg_rate_limited_and_read_only(h: Harness):
    r = h.client.get("/api/device/screenshot")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert (r.headers["x-screen-width"], r.headers["x-screen-height"]) == ("2400", "1080")
    assert r.headers["x-captured-at"] and r.headers["x-cache"] == "miss"
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] == 1280
    h.clock.t += 0.5
    assert h.client.get("/api/device/screenshot").headers["x-cache"] == "hit"
    assert h.client.get("/api/device/screenshot", params={"force": "true"}).headers["x-cache"] == "hit"
    h.clock.t += 0.6  # 1.1 s since capture: force allowed, normal still cached
    assert h.client.get("/api/device/screenshot").headers["x-cache"] == "hit"
    assert h.client.get("/api/device/screenshot", params={"force": "true"}).headers["x-cache"] == "miss"
    h.clock.t += 1.6
    assert h.client.get("/api/device/screenshot").headers["x-cache"] == "miss"
    dev = h.devices[0]
    assert [c.name for c in dev.calls] == ["screenshot"] * 3
    assert dev.taps == [] and dev.swipes == []


def test_screenshot_device_missing_returns_503(h: Harness):
    h.device_fail = True
    r = h.client.get("/api/device/screenshot")
    assert r.status_code == 503
    assert r.json()["error"] == "device_unavailable"


# ---------- history ----------

def test_history_scan_and_kpis(h: Harness):
    r = h.client.get("/api/history")
    assert r.status_code == 200
    body = r.json()
    names = {s["name"]: s for s in body["sessions"]}
    assert set(names) == {"bb_pro_live_3", "farm_live"}
    assert names["bb_pro_live_3"]["bb_count"] == 2 and names["farm_live"]["hv_count"] == 1
    items = body["items"]
    assert [it["timestamp"][:13] for it in items] == ["2026-12-07T06", "2026-12-07T05", "2026-12-05T14"]
    k = body["kpis"]
    assert k["total_matches"] == 3 and k["hv_count"] == 1 and k["bb_count"] == 2
    assert k["win_rate"] == pytest.approx(66.7)
    assert k["avg_destruction_pct"] == pytest.approx((80 + 40 + 55) / 3, abs=0.01)
    assert k["avg_time_to_first_action_s"] == pytest.approx(6.0)
    assert k["auto_swaps_executed"] == 1
    assert k["llm_rate_pct"] == pytest.approx(66.7)
    fail = items[0]
    required = {"id", "session", "mode", "timestamp", "status", "stars", "destruction_pct", "stages_played",
                "time_to_first_action_s", "total_s", "llm_used", "fallback_reason", "swaps_executed",
                "swaps_count", "banner_detected", "overlay_path", "json_path"}
    assert required <= set(fail)
    assert fail["llm_used"] is False and fail["fallback_reason"] == "request LLM gagal"
    # absolute overlay path from another machine falls back to the session folder
    assert fail["overlay_path"] == "bb_pro_live_3/bb_stage1_overlay_aaaa1111.png"
    win = items[1]
    assert win["swaps_executed"] is True and win["swaps_count"] == 1 and win["llm_used"] is True
    assert win["json_path"] == "bb_pro_live_3/bb_cycle_aaaa1111.json"
    hv = items[2]
    assert hv["mode"] == "home" and hv["overlay_path"] == "farm_live/battle_plan_overlay.png"


def test_history_filters(h: Harness):
    assert [it["mode"] for it in h.client.get("/api/history", params={"mode": "home"}).json()["items"]] == ["home"]
    bb = h.client.get("/api/history", params={"session": "bb_pro_live_3", "limit": 1}).json()
    assert len(bb["items"]) == 1 and bb["total_items"] == 2 and bb["kpis"]["bb_count"] == 2
    assert h.client.get("/api/history", params={"session": "nope"}).json()["items"] == []


def test_history_missing_debug_out(tmp_path: Path):
    root = tmp_path / "empty_repo"
    root.mkdir()
    hh = Harness(root)
    body = hh.client.get("/api/history").json()
    assert body["sessions"] == [] and body["items"] == [] and body["kpis"]["total_matches"] == 0


def test_history_detail_and_traversal_guard(h: Harness, tmp_path: Path):
    ok = h.client.get("/api/history/detail", params={"path": "bb_pro_live_3/bb_cycle_aaaa1111.json"})
    assert ok.status_code == 200 and ok.json()["data"]["outcome"]["stars"] == 2
    for bad in ("../secret.json", "..\\secret.json", "bb_pro_live_3/../../secret.json",
                str(tmp_path / "secret.json"), "C:secret.json", "/etc/passwd.json",
                "bb_pro_live_3/bb_stage1_overlay_aaaa1111.png", "../../.env", ""):
        r = h.client.get("/api/history/detail", params={"path": bad})
        assert r.status_code in (400, 403), (bad, r.status_code)
        assert "secret" not in r.text or r.status_code in (400, 403)
    assert h.client.get("/api/history/detail", params={"path": "nope/missing.json"}).status_code == 404
    assert h.client.get("/api/history/detail", params={"path": "bb_pro_live_3/bb_cycle_cccc3333.json"}).status_code == 422


def test_debug_out_image_guard(h: Harness, tmp_path: Path):
    r = h.client.get("/api/debug-out/image", params={"path": "bb_pro_live_3/bb_stage1_overlay_aaaa1111.png"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert r.content == (FIXTURES / "bases" / "base_001.png").read_bytes()
    for bad in ("../secret.png", str(tmp_path / "secret.png"), "bb_pro_live_3/bb_cycle_aaaa1111.json",
                "..%2fsecret.png", "farm_live/../../secret.png", "\\\\server\\share\\x.png"):
        r = h.client.get("/api/debug-out/image", params={"path": bad})
        assert r.status_code in (400, 403, 404), (bad, r.status_code)
        assert r.headers["content-type"].startswith("application/json")


def test_resolve_safe_path_symlink_escape(tmp_path: Path):
    root = tmp_path / "dbg"
    root.mkdir()
    target = tmp_path / "outside.png"
    target.write_bytes(b"x")
    link = root / "link.png"
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlink tidak didukung di environment ini")
    with pytest.raises(UnsafePathError) as exc:
        resolve_safe_path(root, "link.png", {".png"})
    assert exc.value.status_code == 403


# ---------- strategy memory ----------

def _seed_memory(repo: Path) -> Path:
    path = repo / "debug_out" / "strategy_memory.json"
    eps = [_episode(0.8, "PROVEN: funnel TL", "2026-12-01T00:00:00+00:00"),
           _episode(0.55, "MIXED: funnel TL", "2026-12-02T00:00:00+00:00"),
           _episode(0.2, "AVOID: single point", "2026-12-03T00:00:00+00:00")]
    path.write_text(json.dumps({"version": 1, "episodes": eps}), encoding="utf-8")
    return path


def test_memory_summary_and_filters(h: Harness):
    _seed_memory(h.repo)
    body = h.client.get("/api/memory").json()
    assert body["total"] == 3 and body["win_rate"] == pytest.approx(33.3)
    assert body["avg_score"] == pytest.approx(0.517, abs=0.001)
    assert body["best_style"] == "two_side_funnel" and body["best_side"] == "TL"
    assert [e["verdict"] for e in body["episodes"]] == ["AVOID", "MIXED", "PROVEN"]
    assert "Memori taktik" in body["summary_text"]
    avoid = h.client.get("/api/memory", params={"verdict": "avoid"}).json()
    assert [e["lesson"] for e in avoid["episodes"]] == ["AVOID: single point"]
    assert h.client.get("/api/memory", params={"mode": "builder"}).json()["total"] == 0
    assert h.client.get("/api/memory", params={"verdict": "GOOD"}).status_code == 400
    assert h.client.get("/api/memory", params={"mode": "war"}).status_code == 400
    assert h.client.post("/api/memory/recalibrate").json() == {"changed": 0, "total": 3}


def test_memory_reset_requires_confirm_and_backs_up(h: Harness):
    path = _seed_memory(h.repo)
    original = path.read_text(encoding="utf-8")
    for body in (None, {}, {"confirm": "reset"}, {"confirm": "ya"}):
        r = h.client.post("/api/memory/reset", json=body)
        assert r.status_code == 400
    assert path.read_text(encoding="utf-8") == original
    h.runner.running = True
    assert h.client.post("/api/memory/reset", json={"confirm": "RESET"}).status_code == 409
    h.runner.running = False
    r = h.client.post("/api/memory/reset", json={"confirm": "RESET"})
    assert r.status_code == 200 and r.json() == {"ok": True, "backup": "strategy_memory.json.bak", "total": 0}
    assert json.loads(path.read_text(encoding="utf-8"))["episodes"] == []
    assert (path.parent / "strategy_memory.json.bak").read_text(encoding="utf-8") == original
    assert h.client.get("/api/memory").json()["total"] == 0


# ---------- static SPA ----------

def test_static_fallback_when_not_built(h: Harness):
    r = h.client.get("/")
    assert r.status_code == 200 and "belum di-build" in r.text
    assert h.client.get("/api/does-not-exist").status_code == 404
    assert h.client.get("/api/does-not-exist").json() == {"detail": "Not Found"}


def test_static_spa_serving(repo: Path):
    static = repo / "ui" / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<html>SPA-INDEX</html>", encoding="utf-8")
    (static / "assets" / "app.js").write_text("console.log('app')", encoding="utf-8")
    hh = Harness(repo)
    assert "SPA-INDEX" in hh.client.get("/").text
    assert "SPA-INDEX" in hh.client.get("/history/some/deep/route").text
    assert hh.client.get("/assets/app.js").text == "console.log('app')"
    leak = hh.client.get("/%2e%2e/%2e%2e/.env")
    assert SECRET_KEY not in leak.text
    assert hh.client.get("/api/nope").status_code == 404
