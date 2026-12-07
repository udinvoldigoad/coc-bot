"""Strict security & live-safety QA audit suite for the UI backend (T67).

Covers:
1. Live Safety Gate (`live=True` rejected unless `live_confirm == "ya"` exact; 0 subprocesses spawned).
2. Zero API Key Leakage (`LLM_API_KEY` never returned raw, masked/empty `PUT` preserves key,
   non-whitelist dangerous keys like `PATH` / `PYTHONPATH` rejected/ignored, newline injection blocked).
3. Path Traversal Protection (`/api/debug-out/image`, `/api/history/detail`, `/api/run/start`,
   symlink escape, static SPA catch-all).
4. Memory Reset Gate (`{"confirm": "RESET"}` exact required; active run blocks reset with 409).
5. Loopback-Only Guard (`ui/__main__.py` host locked to `127.0.0.1` & rejects `0.0.0.0`,
   `LocalOnlyGuard` blocks foreign Host/Origin on HTTP & WebSocket) and Read-Only Mirror Rate Limit.
"""

from __future__ import annotations

import functools
import json
import os
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from ui import __main__ as ui_launcher
from ui.server import DEFAULT_HOST, create_app
from ui.services.config_store import (
    MASK,
    ConfigStore,
    ConfigValidationError,
    parse_env_text,
)
from ui.services.preflight import ScreenshotMirror, ping_llm

BASE_URL = "http://127.0.0.1:8765"
SENSITIVE_API_KEY = "sk-secret-super-sensitive-9999"


def _create_security_repo(tmp_path: Path) -> tuple[Path, Path]:
    """Create isolated temporary workspace with a real dummy `main.py` that drops a marker if spawned."""
    root = tmp_path / "sec_repo"
    (root / "debug_out" / "session").mkdir(parents=True)
    spawn_marker = tmp_path / "subprocess_spawned_marker.json"

    dummy_main = textwrap.dedent(
        f"""\
        from __future__ import annotations
        import json
        import sys
        from pathlib import Path

        stdin_line = sys.stdin.readline().strip() if not sys.stdin.closed else ""
        Path({str(spawn_marker)!r}).write_text(
            json.dumps({{"argv": sys.argv[1:], "stdin": stdin_line}}),
            encoding="utf-8",
        )
        print("INFO dummy security child finished", flush=True)
        """
    )
    (root / "main.py").write_text(dummy_main, encoding="utf-8")
    (root / "requirements.txt").write_text("fastapi\n", encoding="utf-8")
    (root / "debug_out" / "session" / "not_an_image.txt").write_text("plain text inside debug_out", encoding="utf-8")
    (root / ".env").write_text(
        "# Security QA .env\n"
        "LLM_BASE_URL=http://127.0.0.1:20128/v1\n"
        f"LLM_API_KEY={SENSITIVE_API_KEY}\n"
        "LLM_MODEL=cx/gpt-5.4\n",
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text("# outer main.py", encoding="utf-8")
    (tmp_path / ".env").write_text(f"OUTER_SECRET={SENSITIVE_API_KEY}\n", encoding="utf-8")
    return root, spawn_marker


# ---------- 1. Live Safety Gate ----------

@pytest.mark.parametrize(
    "bad_confirm",
    [
        "",
        "YA",
        "yes",
        "ya ",
        " ya",
        "Ya",
        "yA",
        "y",
        "true",
        "1",
        "ya\n",
        "ya\t",
    ],
)
def test_live_safety_gate_rejects_non_exact_ya_and_spawns_zero_subprocesses(
    tmp_path: Path, bad_confirm: str
) -> None:
    root, marker = _create_security_repo(tmp_path)
    app = create_app(repo_root=root, python_executable=sys.executable)

    with TestClient(app, base_url=BASE_URL) as client:
        resp = client.post(
            "/api/run/start",
            json={"mode": "builder", "live": True, "live_confirm": bad_confirm},
        )
        assert resp.status_code == 400, f"live_confirm={bad_confirm!r} seharusnya ditolak HTTP 400"
        assert not marker.exists(), f"Subprocess TIDAK BOLEH dijalankan saat live_confirm={bad_confirm!r}!"
        assert client.get("/api/run/status").json()["running"] is False


def test_live_safety_gate_rejects_omitted_confirm_and_allows_only_exact_ya_with_dummy(
    tmp_path: Path,
) -> None:
    root, marker = _create_security_repo(tmp_path)
    app = create_app(repo_root=root, python_executable=sys.executable)

    with TestClient(app, base_url=BASE_URL) as client:
        # Omitted live_confirm when live=True -> HTTP 400 & 0 subprocess spawned
        r_missing = client.post("/api/run/start", json={"mode": "home", "live": True})
        assert r_missing.status_code == 400
        assert not marker.exists()

        # Exact live_confirm == "ya" -> allowed (executes dummy script in tmp_path, 0 ADB!)
        r_ok = client.post(
            "/api/run/start",
            json={
                "mode": "builder",
                "live": True,
                "live_confirm": "ya",
                "debug_out": "debug_out/live_gate_dummy",
            },
        )
        assert r_ok.status_code == 200, r_ok.text

        # Wait for dummy child exit
        deadline = time.monotonic() + 5.0
        while client.get("/api/run/status").json()["running"] and time.monotonic() < deadline:
            time.sleep(0.02)

        assert marker.is_file()
        recorded = json.loads(marker.read_text(encoding="utf-8"))
        assert "--live" in recorded["argv"]
        assert recorded["stdin"] == "ya"

        # live_confirm token MUST be stripped from status.config
        st = client.get("/api/run/status").json()
        assert st["config"] is not None
        assert "live_confirm" not in st["config"]


# ---------- 2. Zero API Key Leakage & Whitelist Enforcement ----------

def test_zero_api_key_leakage_across_config_preflight_and_test_llm(tmp_path: Path) -> None:
    root, _ = _create_security_repo(tmp_path)

    def failing_llm(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    real_pinger = functools.partial(ping_llm, transport=httpx.MockTransport(failing_llm))
    app = create_app(repo_root=root, python_executable=sys.executable, llm_pinger=real_pinger)

    with TestClient(app, base_url=BASE_URL) as client:
        # 1. GET /api/config MUST NEVER contain raw key or inner secret substring
        r_cfg = client.get("/api/config")
        assert r_cfg.status_code == 200
        assert SENSITIVE_API_KEY not in r_cfg.text
        assert "secret-super-sensitive" not in r_cfg.text
        body = r_cfg.json()
        assert body["api_key_set"] is True
        assert body["api_key_masked"] == f"sk-{MASK}9999"
        assert "llm_api_key" not in body
        assert "LLM_API_KEY" not in body

        # 2. GET /api/preflight & POST /api/config/test-llm MUST NEVER leak raw key even on error
        r_pf = client.get("/api/preflight")
        assert r_pf.status_code == 200
        assert SENSITIVE_API_KEY not in r_pf.text
        assert "secret-super-sensitive" not in r_pf.text

        r_test = client.post("/api/config/test-llm", json={})
        assert r_test.status_code == 200
        assert SENSITIVE_API_KEY not in r_test.text
        assert "secret-super-sensitive" not in r_test.text


def test_config_put_masked_or_empty_preserves_original_api_key(tmp_path: Path) -> None:
    root, _ = _create_security_repo(tmp_path)
    env_file = root / ".env"
    app = create_app(repo_root=root, python_executable=sys.executable)

    with TestClient(app, base_url=BASE_URL) as client:
        masked = client.get("/api/config").json()["api_key_masked"]
        assert masked == f"sk-{MASK}9999"

        # Case A: Sending back api_key_masked while changing LLM_MODEL
        r1 = client.put(
            "/api/config",
            json={"llm_api_key": masked, "llm_model": "cx/claude-opus"},
        )
        assert r1.status_code == 200
        assert SENSITIVE_API_KEY not in r1.text
        parsed_after_masked = parse_env_text(env_file.read_text(encoding="utf-8"))
        assert parsed_after_masked["LLM_API_KEY"] == SENSITIVE_API_KEY
        assert parsed_after_masked["LLM_MODEL"] == "cx/claude-opus"

        # Case B: Sending empty string "" while changing LLM_MODEL again
        r2 = client.put(
            "/api/config",
            json={"llm_api_key": "", "llm_model": "cx/gemini-2.5-pro"},
        )
        assert r2.status_code == 200
        assert SENSITIVE_API_KEY not in r2.text
        parsed_after_empty = parse_env_text(env_file.read_text(encoding="utf-8"))
        assert parsed_after_empty["LLM_API_KEY"] == SENSITIVE_API_KEY
        assert parsed_after_empty["LLM_MODEL"] == "cx/gemini-2.5-pro"


@pytest.mark.parametrize(
    "dangerous_key,dangerous_val",
    [
        ("PATH", "C:/attacker/bin"),
        ("PYTHONPATH", "C:/attacker/ evil_pkg"),
        ("PYTHONSTARTUP", "C:/attacker/hook.py"),
        ("LD_PRELOAD", "/tmp/evil.so"),
        ("COMSPEC", "C:/attacker/cmd.exe"),
    ],
)
def test_config_put_blocks_non_whitelist_keys_and_env_newline_injection(
    tmp_path: Path, dangerous_key: str, dangerous_val: str
) -> None:
    root, _ = _create_security_repo(tmp_path)
    env_file = root / ".env"
    app = create_app(repo_root=root, python_executable=sys.executable)

    with TestClient(app, base_url=BASE_URL) as client:
        # Attempt to inject non-whitelisted environment keys via HTTP PUT
        r = client.put(
            "/api/config",
            json={
                dangerous_key: dangerous_val,
                dangerous_key.lower(): dangerous_val,
                "llm_model": "cx/safe-model",
            },
        )
        assert r.status_code in (200, 400, 422)
        env_raw = env_file.read_text(encoding="utf-8")
        parsed = parse_env_text(env_raw)
        assert dangerous_key not in parsed
        assert dangerous_key.lower() not in parsed
        assert dangerous_val not in env_raw

        # Attempt newline injection inside a whitelisted field -> MUST return HTTP 400
        before = env_file.read_text(encoding="utf-8")
        r_inj = client.put(
            "/api/config",
            json={"llm_model": f"cx/gpt\n{dangerous_key}={dangerous_val}"},
        )
        assert r_inj.status_code == 400
        assert env_file.read_text(encoding="utf-8") == before

    # Direct ConfigStore service call MUST explicitly reject non-whitelist keys
    store = ConfigStore(env_file)
    with pytest.raises(ConfigValidationError):
        store.update({dangerous_key: dangerous_val})


# ---------- 3. Path Traversal Protection ----------

@pytest.mark.parametrize(
    "malicious_path",
    [
        "../.env",
        "../../main.py",
        "C:/Windows/win.ini",
        "../requirements.txt",
        "session/not_an_image.txt",
        "..\\.env",
        "..\\..\\main.py",
        "C:\\Windows\\win.ini",
        "session/../../.env",
        "/etc/passwd",
        "\\\\evil-server\\share\\leak.png",
        "session/img.png\x00.txt",
    ],
)
def test_debug_out_image_blocks_path_traversal_and_disallowed_extensions(
    tmp_path: Path, malicious_path: str
) -> None:
    root, _ = _create_security_repo(tmp_path)
    app = create_app(repo_root=root, python_executable=sys.executable)

    with TestClient(app, base_url=BASE_URL) as client:
        resp = client.get("/api/debug-out/image", params={"path": malicious_path})
        assert resp.status_code in (400, 403), (malicious_path, resp.status_code, resp.text)
        assert SENSITIVE_API_KEY not in resp.text
        assert "plain text inside debug_out" not in resp.text


@pytest.mark.parametrize(
    "malicious_path",
    [
        "../.env",
        "../../main.py",
        "C:/Windows/win.ini",
        "../requirements.txt",
        "session/not_an_image.txt",
        "..\\.env",
        "session/../../.env",
    ],
)
def test_history_detail_blocks_path_traversal_and_non_json(
    tmp_path: Path, malicious_path: str
) -> None:
    root, _ = _create_security_repo(tmp_path)
    app = create_app(repo_root=root, python_executable=sys.executable)

    with TestClient(app, base_url=BASE_URL) as client:
        resp = client.get("/api/history/detail", params={"path": malicious_path})
        assert resp.status_code in (400, 403), (malicious_path, resp.status_code, resp.text)
        assert SENSITIVE_API_KEY not in resp.text


def test_symlink_escape_inside_debug_out_rejected_with_403(tmp_path: Path) -> None:
    root, _ = _create_security_repo(tmp_path)
    outside_png = tmp_path / "outside_secret.png"
    outside_png.write_bytes(b"\x89PNG\r\n\x1a\nsecret")
    outside_json = tmp_path / "outside_secret.json"
    outside_json.write_text('{"leaked": true}', encoding="utf-8")

    sym_png = root / "debug_out" / "session" / "escape.png"
    sym_json = root / "debug_out" / "session" / "escape.json"
    try:
        os.symlink(outside_png, sym_png)
        os.symlink(outside_json, sym_json)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation requires elevated privilege on this Windows setup")

    app = create_app(repo_root=root, python_executable=sys.executable)
    with TestClient(app, base_url=BASE_URL) as client:
        r_img = client.get("/api/debug-out/image", params={"path": "session/escape.png"})
        assert r_img.status_code == 403
        r_js = client.get("/api/history/detail", params={"path": "session/escape.json"})
        assert r_js.status_code == 403


@pytest.mark.parametrize(
    "unsafe_payload",
    [
        {"debug_out": "../outside"},
        {"debug_out": "..\\outside"},
        {"debug_out": "debug_out/../../outside"},
        {"debug_out": "C:/Windows/Temp/cocbot_out"},
        {"debug_out": "/tmp/outside"},
        {"debug_out": "outside_debug_out/session1"},
        {"memory_file": "../outside_memory.json"},
        {"memory_file": "C:/Windows/Temp/mem.json"},
    ],
)
def test_run_start_rejects_unsafe_debug_out_and_memory_paths_with_400(
    tmp_path: Path, unsafe_payload: dict[str, Any]
) -> None:
    root, marker = _create_security_repo(tmp_path)
    app = create_app(repo_root=root, python_executable=sys.executable)

    with TestClient(app, base_url=BASE_URL) as client:
        resp = client.post("/api/run/start", json=unsafe_payload)
        assert resp.status_code == 400, (unsafe_payload, resp.status_code, resp.text)
        assert not marker.exists()


# ---------- 4. Memory Reset Confirmation Gate ----------

@pytest.mark.parametrize(
    "bad_body",
    [
        None,
        {},
        {"confirm": ""},
        {"confirm": "reset"},
        {"confirm": "RESET "},
        {"confirm": " RESET"},
        {"confirm": "ya"},
        {"confirm": "YES"},
    ],
)
def test_memory_reset_gate_rejects_without_exact_reset_token(
    tmp_path: Path, bad_body: dict[str, Any] | None
) -> None:
    root, _ = _create_security_repo(tmp_path)
    mem_file = root / "debug_out" / "strategy_memory.json"
    original_content = json.dumps({"version": 1, "episodes": [{"lesson": "keep-me", "score": 0.9}]})
    mem_file.write_text(original_content, encoding="utf-8")

    app = create_app(repo_root=root, python_executable=sys.executable, memory_path=mem_file)
    with TestClient(app, base_url=BASE_URL) as client:
        resp = (
            client.post("/api/memory/reset")
            if bad_body is None
            else client.post("/api/memory/reset", json=bad_body)
        )
        assert resp.status_code == 400
        assert mem_file.read_text(encoding="utf-8") == original_content
        assert not mem_file.with_name("strategy_memory.json.bak").exists()


# ---------- 5. Loopback-Only Guard & Read-Only Mirror Rate Limit ----------

def test_launcher_loopback_default_and_rejects_non_loopback_bind(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ui_launcher.HOST == "127.0.0.1"
    assert DEFAULT_HOST == "127.0.0.1"

    parsed = ui_launcher.parse_args([])
    assert parsed.port == 8765
    assert not hasattr(parsed, "host") or getattr(parsed, "host") == "127.0.0.1"

    # Rejects --host 0.0.0.0 and any LAN bind flags
    for forbidden_argv in (
        ["--host", "0.0.0.0"],
        ["--host=0.0.0.0"],
        ["--host", "192.168.1.100"],
    ):
        with pytest.raises(SystemExit) as exc:
            ui_launcher.parse_args(forbidden_argv)
        assert exc.value.code != 0

    # Verify main() always binds uvicorn strictly to 127.0.0.1
    uvicorn_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(ui_launcher, "port_available", lambda port, host="127.0.0.1": True)
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: uvicorn_calls.append(kw))
    rc = ui_launcher.main(["--port", "8899", "--no-browser"])
    assert rc == 0
    assert len(uvicorn_calls) == 1
    assert uvicorn_calls[0]["host"] == "127.0.0.1"
    assert uvicorn_calls[0]["port"] == 8899


@pytest.mark.parametrize(
    "bad_base_url",
    [
        "http://0.0.0.0:8765",
        "http://192.168.1.50:8765",
        "http://evil-rebind.attacker.com:8765",
    ],
)
def test_local_only_guard_blocks_non_loopback_host_and_origin_on_http_and_ws(
    tmp_path: Path, bad_base_url: str
) -> None:
    root, marker = _create_security_repo(tmp_path)
    app = create_app(repo_root=root, python_executable=sys.executable)

    # Non-loopback Host header -> HTTP 403
    with TestClient(app, base_url=bad_base_url) as foreign_client:
        assert foreign_client.get("/api/health").status_code == 403
        assert foreign_client.get("/api/config").status_code == 403
        assert foreign_client.post("/api/run/start", json={}).status_code == 403
        assert not marker.exists()

    # Loopback Host but malicious Origin header -> HTTP 403 & WS close 1008
    with TestClient(app, base_url=BASE_URL) as local_client:
        for bad_origin in ("http://0.0.0.0:8765", "http://evil.example", "https://localhost:8765", "null"):
            r = local_client.post("/api/run/start", json={}, headers={"Origin": bad_origin})
            assert r.status_code == 403, bad_origin
            assert not marker.exists()

            with pytest.raises(WebSocketDisconnect) as ws_exc:
                with local_client.websocket_connect(
                    "ws://127.0.0.1:8765/ws/live", headers={"Origin": bad_origin}
                ) as ws:
                    ws.receive_json()
            assert ws_exc.value.code == 1008


def test_readonly_mirror_rate_limit_prevents_screencap_flood_and_never_taps(tmp_path: Path) -> None:
    root, _ = _create_security_repo(tmp_path)
    now = 1_000.0
    screencap_calls = 0

    class StrictReadOnlyDevice:
        def screenshot(self) -> np.ndarray:
            nonlocal screencap_calls
            screencap_calls += 1
            return np.zeros((1080, 2400, 3), dtype=np.uint8)

        def __getattr__(self, name: str) -> Any:
            raise AssertionError(f"Forbidden device method accessed by mirror: {name}")

    mirror = ScreenshotMirror(
        device_factory=lambda _serial: StrictReadOnlyDevice(),
        min_interval_s=1.5,
        force_interval_s=1.0,
        clock=lambda: now,
    )
    app = create_app(repo_root=root, python_executable=sys.executable, screenshot_mirror=mirror)

    with TestClient(app, base_url=BASE_URL) as client:
        # Burst of 10 rapid requests (including force=true within 1.0s) -> only 1 screenshot() call!
        for i in range(10):
            now += 0.05  # total +0.5s (< 1.0s force_interval_s and < 1.5s min_interval_s)
            r = client.get("/api/device/screenshot", params={"force": "true" if i % 2 else "false"})
            assert r.status_code == 200
            assert r.headers["x-cache"] == ("miss" if i == 0 else "hit")
        assert screencap_calls == 1
