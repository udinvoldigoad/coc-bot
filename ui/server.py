"""FastAPI app for the local web command center (`python -m ui`, http://127.0.0.1:8765).

Security model (loopback-only tool that can drive a real phone):
- `LocalOnlyGuard` (outermost ASGI middleware): Host header must be loopback
  (anti DNS-rebinding) and any `Origin` header must be `http://127.0.0.1:*` /
  `http://localhost:*` (anti CSRF / cross-site WebSocket hijacking).
- CORS allows only the same loopback origins.
- Live safety gate at API level: `live=True` requires `live_confirm == "ya"` (HTTP 400).
- `LLM_API_KEY` is never returned (see `ui.services.config_store`).
- File endpoints only serve files inside `debug_out/` with whitelisted suffixes.
- Device endpoints are read-only (screencap / wm size); nothing here taps the phone.

`BotRunner`/`RunConfig` come from `ui.services.runner` (T65); when that module is
missing the app still starts with an "unavailable" runner. Tests inject `runner=`.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import inspect
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Optional

from fastapi import Body, FastAPI, HTTPException, Query, WebSocket
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.websockets import WebSocketDisconnect

from ui.api_models import (
    API_VERSION,
    ConfigUpdateRequest,
    HealthResponse,
    LLMTestRequest,
    MemoryResetRequest,
    RunStartRequest,
    RunStopRequest,
)
from ui.services.config_store import API_KEY, ConfigStore, ConfigValidationError, is_masked_or_empty
from ui.services.history import (
    IMAGE_SUFFIXES,
    JSON_SUFFIXES,
    MAX_JSON_BYTES,
    HistoryScanner,
    UnsafePathError,
    resolve_safe_path,
    to_relative,
)
from ui.services.preflight import (
    DeviceUnavailableError,
    ScreenshotMirror,
    calibration_status,
    check_adb,
    ping_llm,
)

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
HEARTBEAT_S = 15.0
WS_QUEUE_SIZE = 1000
WS_SNAPSHOT_LOGS = 150
LIVE_CONFIRM_WORD = "ya"
MEMORY_RESET_WORD = "RESET"
ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
LOOPBACK_ORIGIN_RE = re.compile(r"^http://(127\.0\.0\.1|localhost)(:\d{1,5})?$")
VERDICTS = ("PROVEN", "MIXED", "AVOID")

# ---------- runner (T65) import, defensive ----------

try:  # pragma: no cover - depends on T65 merge state
    from ui.services.runner import BotRunner, RunConfig  # type: ignore

    RUNNER_IMPORT_ERROR: str | None = None
except Exception as _exc:  # module missing in an isolated worktree, or broken
    RUNNER_IMPORT_ERROR = f"{type(_exc).__name__}: {_exc}"
    BotRunner = None  # type: ignore[assignment]

    @dataclasses.dataclass
    class RunConfig:  # type: ignore[no-redef]
        """Fallback mirror of T65 `RunConfig` (only used when runner.py is absent)."""

        mode: str = "builder"
        live: bool = False
        live_confirm: str = ""
        loop: bool = False
        auto_nav: bool = True
        debug_out: str = ""
        serial: Optional[str] = None
        min_gold: Optional[int] = None
        min_elixir: Optional[int] = None
        min_de: Optional[int] = None
        max_skips: Optional[int] = None
        bb_max_stage: int = 2
        bb_fast_deploy: bool = False
        no_memory: bool = False
        memory_file: Optional[str] = None


class RunnerUnavailableError(RuntimeError):
    """`ui.services.runner` could not be imported/constructed (HTTP 503)."""


class UnavailableRunner:
    """Stand-in runner so the UI still works (history/config/preflight) without T65."""

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def status(self) -> dict[str, Any]:
        return {
            "running": False, "pid": None, "state": "unavailable", "mode": None, "live": False,
            "started_at": None, "debug_out": None, "latest_overlay": None, "latest_cycle_json": None,
            "banner_detected": False, "last_swap_summary": None, "exit_code": None, "config": None,
            "error": f"BotRunner belum tersedia: {self.reason}",
        }

    def start(self, config: Any) -> dict[str, Any]:
        raise RunnerUnavailableError(f"BotRunner belum tersedia: {self.reason}")

    def stop(self, timeout_s: float = 5.0) -> dict[str, Any]:
        return self.status()

    def get_logs(self, limit: int = 300) -> list[dict[str, Any]]:
        return []


# ---------- helpers ----------

def _json_default(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    return str(obj)


def dumps(payload: Any) -> str:
    return json.dumps(payload, default=_json_default, ensure_ascii=False)


def _jsonable(payload: Any) -> Any:
    return json.loads(dumps(payload))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run_config_fields() -> set[str]:
    if dataclasses.is_dataclass(RunConfig):
        return {f.name for f in dataclasses.fields(RunConfig)}
    model_fields = getattr(RunConfig, "model_fields", None)
    if isinstance(model_fields, dict):
        return set(model_fields)
    return {name for name in inspect.signature(RunConfig).parameters if name != "self"}


def build_run_config(req: RunStartRequest) -> Any:
    names = _run_config_fields()
    data = {k: v for k, v in req.model_dump().items() if k in names}
    return RunConfig(**data)


def _validate_user_rel_path(value: str, field: str) -> None:
    """Reject absolute paths / `..` for user-supplied run paths (runner re-validates)."""
    if not value:
        return
    if "\x00" in value or "\n" in value or "\r" in value:
        raise HTTPException(400, f"{field} tidak valid")
    win = PureWindowsPath(value)
    posix = PurePosixPath(value.replace("\\", "/"))
    if win.drive or win.root or posix.is_absolute():
        raise HTTPException(400, f"{field} harus path relatif di dalam repo (bukan absolut)")
    if any(part == ".." for part in posix.parts):
        raise HTTPException(400, f"{field} tidak boleh berisi '..'")


def _hostname(host_header: str) -> str:
    host = host_header.strip().lower()
    if host.startswith("["):
        end = host.find("]")
        return host[1:end] if end > 0 else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


class LocalOnlyGuard:
    """Pure ASGI middleware (covers HTTP + WebSocket): loopback Host + loopback Origin only."""

    def __init__(self, app: Any, allowed_hosts: frozenset[str] = ALLOWED_HOSTS) -> None:
        self.app = app
        self.allowed_hosts = allowed_hosts

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope["type"] in ("http", "websocket"):
            headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
            reason = None
            if _hostname(headers.get("host", "")) not in self.allowed_hosts:
                reason = "host tidak diizinkan (hanya 127.0.0.1/localhost)"
            origin = headers.get("origin")
            if origin is not None and not LOOPBACK_ORIGIN_RE.match(origin.strip()):
                reason = "origin tidak diizinkan (hanya http://127.0.0.1 / http://localhost)"
            if reason is not None:
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008, "reason": reason})
                    return
                response = JSONResponse({"detail": reason}, status_code=403)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


class LiveHub:
    """Fan-out of runner events (from any thread) to every `/ws/live` client."""

    def __init__(self, queue_size: int = WS_QUEUE_SIZE) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.queue_size = queue_size
        self._clients: set[asyncio.Queue] = set()
        self.transform: Callable[[dict], dict] = lambda e: e

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def publish(self, event: dict[str, Any]) -> None:
        """Thread-safe; silently dropped when no event loop is bound yet."""
        loop = self.loop
        if loop is None or loop.is_closed():
            return
        try:
            payload = self.transform(dict(event)) if isinstance(event, dict) else {"type": "log", "message": str(event)}
        except Exception:
            payload = event if isinstance(event, dict) else {"type": "log", "message": str(event)}
        try:
            loop.call_soon_threadsafe(self._fanout, payload)
        except RuntimeError:  # loop closed during shutdown
            pass

    def _fanout(self, event: dict[str, Any]) -> None:
        for q in list(self._clients):
            if q.full():
                try:
                    q.get_nowait()  # drop oldest for slow clients
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass

    def register(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=self.queue_size)
        self._clients.add(q)
        return q

    def unregister(self, q: asyncio.Queue) -> None:
        self._clients.discard(q)


def _fallback_html(static_dir: Path) -> str:
    return f"""<!doctype html>
<html lang="id"><head><meta charset="utf-8"><title>cocbot Command Center</title>
<style>body{{font-family:system-ui,sans-serif;background:#0f1115;color:#e6e6e6;max-width:720px;margin:4rem auto;padding:0 1rem}}
code{{background:#1c1f26;padding:.1rem .35rem;border-radius:4px}}a{{color:#7cc4ff}}</style></head>
<body><h1>cocbot Command Center</h1>
<p>Backend API aktif, tetapi UI frontend belum di-build (<code>{static_dir.name}/index.html</code> tidak ada).</p>
<p>Build frontend ke <code>ui/static/</code>, lalu muat ulang halaman ini.</p>
<ul><li><a href="/api/health">/api/health</a></li><li><a href="/api/preflight">/api/preflight</a></li>
<li><a href="/api/history">/api/history</a></li><li><a href="/docs">/docs</a> (OpenAPI)</li></ul>
</body></html>"""


# ---------- app factory ----------

def create_app(
    repo_root: Path | str | None = None,
    runner: Any = None,
    *,
    debug_out_root: Path | str | None = None,
    env_path: Path | str | None = None,
    memory_path: Path | str | None = None,
    static_dir: Path | str | None = None,
    python_executable: str | None = None,
    adb_checker: Callable[..., dict[str, Any]] | None = None,
    llm_pinger: Callable[..., dict[str, Any]] | None = None,
    calibration_fn: Callable[[Path], dict[str, Any]] | None = None,
    screenshot_mirror: ScreenshotMirror | None = None,
    heartbeat_s: float = HEARTBEAT_S,
    allowed_hosts: frozenset[str] = ALLOWED_HOSTS,
    stop_runner_on_shutdown: bool = True,
) -> FastAPI:
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    debug_root = Path(debug_out_root).resolve() if debug_out_root is not None else root / "debug_out"
    static_root = Path(static_dir).resolve() if static_dir is not None else STATIC_DIR
    if memory_path is None:
        from strategy.memory import DEFAULT_MEMORY_PATH

        mem = Path(DEFAULT_MEMORY_PATH)
        memory_file = mem if mem.is_absolute() else root / mem
    else:
        memory_file = Path(memory_path)
    store = ConfigStore(Path(env_path) if env_path is not None else root / ".env")
    scanner = HistoryScanner(debug_root)
    hub = LiveHub()
    adb_check = adb_checker or check_adb
    llm_ping = llm_pinger or ping_llm
    calib = calibration_fn or calibration_status
    mirror = screenshot_mirror or ScreenshotMirror()

    def rel(path: Any) -> str | None:
        if not isinstance(path, (str, Path)) or not str(path):
            return None
        return to_relative(debug_root, path)

    def enrich(payload: dict[str, Any]) -> dict[str, Any]:
        for key in ("latest_overlay", "latest_cycle_json", "overlay", "path", "overlay_path", "cycle_json"):
            val = payload.get(key)
            if isinstance(val, (str, Path)):
                resolved_rel = rel(val)
                if f"{key}_rel" not in payload:
                    payload[f"{key}_rel"] = resolved_rel
                if key in ("latest_overlay", "latest_cycle_json") and resolved_rel:
                    payload[key] = resolved_rel
                elif key in ("latest_overlay", "latest_cycle_json") and isinstance(val, str):
                    payload[key] = val.replace("\\", "/")
        evt_type = payload.get("type")
        if evt_type == "overlay" and not payload.get("latest_overlay"):
            candidate = payload.get("path_rel") or (
                str(payload["path"]).replace("\\", "/") if isinstance(payload.get("path"), (str, Path)) else None
            )
            if candidate:
                payload["latest_overlay"] = candidate
        elif evt_type == "cycle_json" and not payload.get("latest_cycle_json"):
            candidate = payload.get("path_rel") or (
                str(payload["path"]).replace("\\", "/") if isinstance(payload.get("path"), (str, Path)) else None
            )
            if candidate:
                payload["latest_cycle_json"] = candidate
        if isinstance(payload.get("status"), dict):
            enrich(payload["status"])
        return payload

    hub.transform = enrich

    if runner is None:
        if BotRunner is None:
            runner = UnavailableRunner(RUNNER_IMPORT_ERROR or "ui.services.runner tidak ditemukan")
        else:
            try:
                runner = BotRunner(repo_root=root, python_executable=python_executable or sys.executable,
                                   on_event=hub.publish)
            except Exception as exc:  # signature drift while T65 is in progress
                log.exception("BotRunner gagal dibuat")
                runner = UnavailableRunner(f"{type(exc).__name__}: {exc}")
    elif hasattr(runner, "on_event") and getattr(runner, "on_event", None) is None:
        try:
            runner.on_event = hub.publish
        except Exception:
            pass

    def runner_status() -> dict[str, Any]:
        try:
            status = _jsonable(runner.status())
        except Exception as exc:
            status = {"running": False, "state": "error", "error": f"status gagal: {exc}"}
        if not isinstance(status, dict):
            status = {"running": False, "state": "unknown", "raw": status}
        status["runner_available"] = not isinstance(runner, UnavailableRunner)
        return enrich(status)

    def runner_logs(limit: int) -> list[dict[str, Any]]:
        try:
            logs = runner.get_logs(limit)
        except TypeError:
            logs = runner.get_logs(limit=limit)
        except Exception as exc:
            return [{"ts": _now_iso(), "level": "ERROR", "message": f"log gagal dibaca: {exc}"}]
        return _jsonable(list(logs or []))

    def is_running() -> bool:
        try:
            return bool(runner.status().get("running"))
        except Exception:
            return False

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        hub.bind(asyncio.get_running_loop())
        yield
        if stop_runner_on_shutdown and is_running():
            try:
                await run_in_threadpool(runner.stop)
            except Exception:
                log.exception("runner.stop saat shutdown gagal")

    app = FastAPI(title="cocbot Command Center", version=API_VERSION, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=LOOPBACK_ORIGIN_RE.pattern,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Screen-Width", "X-Screen-Height", "X-Captured-At", "X-Cache"],
    )
    app.add_middleware(LocalOnlyGuard, allowed_hosts=allowed_hosts)  # outermost

    app.state.repo_root = root
    app.state.debug_out_root = debug_root
    app.state.runner = runner
    app.state.hub = hub
    app.state.config_store = store
    app.state.history = scanner
    app.state.memory_path = memory_file
    app.state.screenshot_mirror = mirror

    # ----- health / preflight / device -----

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> dict[str, Any]:
        return {"ok": True, "version": API_VERSION, "repo_root": str(root)}

    @app.get("/api/preflight")
    def preflight(serial: Optional[str] = Query(default=None, max_length=128)) -> dict[str, Any]:
        cfg = store.effective()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            f_adb = pool.submit(adb_check, serial=serial)
            f_llm = pool.submit(llm_ping, cfg["LLM_BASE_URL"], cfg[API_KEY], cfg["LLM_MODEL"])
            f_cal = pool.submit(calib, root)
            results: dict[str, Any] = {}
            for name, fut in (("adb", f_adb), ("llm", f_llm), ("calibration", f_cal)):
                try:
                    results[name] = fut.result()
                except Exception as exc:
                    results[name] = {"error": f"{type(exc).__name__}: {exc}"}
        llm = dict(results["llm"])
        llm.pop("models", None)
        adb = results["adb"]
        return {
            "adb": adb,
            "llm": llm,
            "calibration": results["calibration"],
            "ready": adb.get("status") == "ready" and bool(llm.get("online")),
            "runner_available": not isinstance(runner, UnavailableRunner),
            "checked_at": _now_iso(),
        }

    @app.get("/api/device/screenshot")
    def device_screenshot(force: bool = False, serial: Optional[str] = Query(default=None, max_length=128)):
        try:
            snap, cached = mirror.get(force=force, serial=serial)
        except DeviceUnavailableError as exc:
            return JSONResponse({"detail": str(exc), "error": "device_unavailable"}, status_code=503)
        return Response(
            snap.jpeg,
            media_type="image/jpeg",
            headers={
                "X-Screen-Width": str(snap.width),
                "X-Screen-Height": str(snap.height),
                "X-Captured-At": snap.captured_at,
                "X-Cache": "hit" if cached else "miss",
                "Cache-Control": "no-store",
            },
        )

    # ----- run control -----

    @app.get("/api/run/status")
    def run_status() -> dict[str, Any]:
        return runner_status()

    @app.post("/api/run/start")
    def run_start(req: RunStartRequest) -> dict[str, Any]:
        if req.live and req.live_confirm != LIVE_CONFIRM_WORD:
            raise HTTPException(400, 'Mode LIVE akan men-tap HP: konfirmasi wajib, isi live_confirm persis "ya".')
        _validate_user_rel_path(req.debug_out, "debug_out")
        _validate_user_rel_path(req.memory_file or "", "memory_file")
        try:
            config = build_run_config(req)
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, f"konfigurasi run tidak valid: {exc}") from exc
        try:
            result = runner.start(config)
        except RunnerUnavailableError as exc:
            raise HTTPException(503, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        payload = _jsonable(result) if isinstance(result, dict) else {}
        payload.setdefault("running", True)
        return enrich(payload)

    @app.post("/api/run/stop")
    def run_stop(req: Optional[RunStopRequest] = Body(default=None)) -> dict[str, Any]:
        timeout_s = req.timeout_s if req is not None else 5.0
        try:
            result = runner.stop(timeout_s=timeout_s)
        except TypeError:
            result = runner.stop()
        payload = _jsonable(result) if isinstance(result, dict) else runner_status()
        return enrich(payload)

    @app.get("/api/run/logs")
    def run_logs(limit: int = Query(default=300, ge=1, le=5000)) -> dict[str, Any]:
        logs = runner_logs(limit)
        return {"logs": logs, "count": len(logs)}

    # ----- live websocket -----

    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket) -> None:
        await ws.accept()
        if hub.loop is None:
            hub.bind(asyncio.get_running_loop())
        queue = hub.register()
        receiver: asyncio.Task | None = None
        try:
            status, logs = await run_in_threadpool(lambda: (runner_status(), runner_logs(WS_SNAPSHOT_LOGS)))
            await ws.send_text(dumps({"type": "snapshot", "status": status, "logs": logs, "ts": time.time()}))

            async def drain() -> None:
                while True:
                    msg = await ws.receive()
                    if msg.get("type") == "websocket.disconnect":
                        return
                    if (msg.get("text") or "").strip().lower() == "ping":
                        try:
                            queue.put_nowait({"type": "pong", "ts": time.time()})
                        except asyncio.QueueFull:
                            pass

            receiver = asyncio.create_task(drain())
            while True:
                getter = asyncio.create_task(queue.get())
                done, _ = await asyncio.wait({getter, receiver}, timeout=heartbeat_s,
                                             return_when=asyncio.FIRST_COMPLETED)
                if getter in done:
                    await ws.send_text(dumps(getter.result()))
                    continue
                getter.cancel()
                if receiver in done:
                    break
                await ws.send_text(dumps({"type": "ping", "ts": time.time()}))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            hub.unregister(queue)
            if receiver is not None and not receiver.done():
                receiver.cancel()

    # ----- history / debug_out files -----

    def safe_file(path: Optional[str], suffixes: frozenset[str]) -> Path:
        try:
            return resolve_safe_path(debug_root, path, suffixes)
        except UnsafePathError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(404, "file tidak ditemukan") from exc

    @app.get("/api/history")
    def history(
        session: Optional[str] = Query(default=None, max_length=200),
        mode: Optional[str] = Query(default=None, max_length=20),
        limit: int = Query(default=100, ge=1, le=5000),
    ) -> dict[str, Any]:
        return scanner.scan(session=session, mode=mode, limit=limit)

    @app.get("/api/history/detail")
    def history_detail(path: str = Query(..., max_length=1024)) -> dict[str, Any]:
        file = safe_file(path, JSON_SUFFIXES)
        if file.stat().st_size > MAX_JSON_BYTES:
            raise HTTPException(413, "file JSON terlalu besar")
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(422, f"JSON rusak / tidak terbaca: {type(exc).__name__}") from exc
        return {"path": file.relative_to(debug_root.resolve()).as_posix(), "data": data}

    @app.get("/api/debug-out/image")
    def debug_out_image(path: str = Query(..., max_length=1024)):
        file = safe_file(path, IMAGE_SUFFIXES)
        media = "image/png" if file.suffix.lower() == ".png" else "image/jpeg"
        return FileResponse(file, media_type=media, headers={"Cache-Control": "no-cache"})

    # ----- strategy memory -----

    def load_memory(*, auto_recalibrate: bool = False):
        from strategy.memory import StrategyMemory

        if auto_recalibrate:
            return StrategyMemory(memory_file)
        mem = StrategyMemory(path=None)
        mem.path = memory_file
        if memory_file.is_file():
            mem._episodes = mem._load()[-mem.max_episodes:]
        return mem

    @app.get("/api/memory")
    def memory_get(
        mode: Optional[str] = Query(default=None, max_length=20),
        verdict: Optional[str] = Query(default=None, max_length=20),
    ) -> dict[str, Any]:
        from strategy.memory import AVOID_SCORE, WIN_SCORE

        mode = (mode or "").strip().lower() or None
        if mode is not None and mode not in ("home", "builder"):
            raise HTTPException(400, "mode harus 'home' atau 'builder'")
        verdict = (verdict or "").strip().upper() or None
        if verdict is not None and verdict not in VERDICTS:
            raise HTTPException(400, "verdict harus PROVEN, MIXED, atau AVOID")
        memory = load_memory()
        eps = [e for e in memory.episodes if mode is None or e.mode == mode]

        def verdict_of(score: float) -> str:
            if score >= WIN_SCORE:
                return "PROVEN"
            if score <= AVOID_SCORE:
                return "AVOID"
            return "MIXED"

        def best_key(groups: dict[str, list[float]]) -> str | None:
            if not groups:
                return None
            return max(groups.items(), key=lambda kv: (sum(kv[1]) / len(kv[1]), len(kv[1])))[0]

        by_style: dict[str, list[float]] = {}
        by_side: dict[str, list[float]] = {}
        for e in eps:
            by_style.setdefault(e.spread_style, []).append(e.score)
            for side in e.entry_sides:
                by_side.setdefault(side, []).append(e.score)
        total = len(eps)
        wins = sum(1 for e in eps if e.score >= WIN_SCORE)
        listed = []
        for e in reversed(eps):  # newest first
            v = verdict_of(e.score)
            if verdict is None or v == verdict:
                listed.append({**dataclasses.asdict(e), "verdict": v})
        return {
            "summary_text": memory.report(mode),
            "total": total,
            "win_rate": round(100.0 * wins / total, 1) if total else 0.0,
            "avg_score": round(sum(e.score for e in eps) / total, 3) if total else 0.0,
            "best_style": best_key(by_style),
            "best_side": best_key(by_side),
            "verdict_counts": {v: sum(1 for e in eps if verdict_of(e.score) == v) for v in VERDICTS},
            "episodes": listed,
            "memory_file": to_relative(root, memory_file) or memory_file.name,
        }

    @app.post("/api/memory/recalibrate")
    def memory_recalibrate() -> dict[str, Any]:
        memory = load_memory()
        changed = memory.recalibrate()
        return {"changed": int(changed), "total": len(memory.episodes)}

    @app.post("/api/memory/reset")
    def memory_reset(req: Optional[MemoryResetRequest] = Body(default=None)) -> dict[str, Any]:
        from strategy.memory import SCHEMA_VERSION

        if req is None or req.confirm != MEMORY_RESET_WORD:
            raise HTTPException(400, 'Reset memori butuh konfirmasi: kirim {"confirm": "RESET"}.')
        if is_running():
            raise HTTPException(409, "Bot sedang berjalan; hentikan dulu sebelum reset memori.")
        backup = None
        if memory_file.is_file():
            backup_path = memory_file.with_name(memory_file.name + ".bak")
            shutil.copy2(memory_file, backup_path)
            backup = backup_path.name
        memory_file.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"version": SCHEMA_VERSION, "episodes": []}, indent=1)
        fd, tmp = tempfile.mkstemp(prefix=f".{memory_file.name}.", suffix=".tmp", dir=memory_file.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp, memory_file)
            tmp = ""
        finally:
            if tmp:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        return {"ok": True, "backup": backup, "total": 0}

    # ----- config (.env) -----

    def config_view() -> dict[str, Any]:
        view = store.public_view()
        try:
            from executor import config as econfig

            defaults = {
                "cocbot_min_gold": econfig.MIN_GOLD, "cocbot_min_elixir": econfig.MIN_ELIXIR,
                "cocbot_min_dark_elixir": econfig.MIN_DARK_ELIXIR, "cocbot_max_skips": econfig.MAX_SKIPS,
            }
        except Exception:
            defaults = {}
        view["defaults"] = defaults

        def _int_or_default(env_key: str, fallback: int) -> int:
            raw = str(view.get(env_key) or "").strip()
            if raw:
                try:
                    return int(raw.replace("_", ""))
                except ValueError:
                    pass
            return int(defaults.get(env_key, fallback))

        raw_timeout = str(view.get("llm_timeout_s") or "").strip()
        try:
            timeout_num: float | int = int(raw_timeout) if raw_timeout.isdigit() else float(raw_timeout)
        except ValueError:
            timeout_num = 30
        view["llm_timeout_s_num"] = timeout_num
        view["min_gold"] = _int_or_default("cocbot_min_gold", 150_000)
        view["min_elixir"] = _int_or_default("cocbot_min_elixir", 150_000)
        view["min_dark_elixir"] = _int_or_default("cocbot_min_dark_elixir", 0)
        view["max_skips"] = _int_or_default("cocbot_max_skips", 30)
        return view

    @app.get("/api/config")
    def config_get() -> dict[str, Any]:
        return config_view()

    @app.put("/api/config")
    def config_put(req: ConfigUpdateRequest) -> dict[str, Any]:
        try:
            changed = store.update(req.to_env_changes())
        except ConfigValidationError as exc:
            raise HTTPException(400, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(500, f".env gagal ditulis: {exc}") from exc
        return {"ok": True, "changed": [k.lower() for k in changed], "config": config_view()}

    @app.post("/api/config/test-llm")
    def config_test_llm(req: Optional[LLMTestRequest] = Body(default=None)) -> dict[str, Any]:
        cfg = store.effective()
        req = req or LLMTestRequest()
        raw_url = req.base_url if req.base_url is not None else req.llm_base_url
        raw_model = req.model if req.model is not None else req.llm_model
        raw_key = req.api_key if req.api_key is not None else req.llm_api_key
        base_url = (raw_url or "").strip() or cfg["LLM_BASE_URL"]
        model = (raw_model or "").strip() or cfg["LLM_MODEL"]
        api_key = cfg[API_KEY] if is_masked_or_empty(raw_key) else (raw_key or "").strip()
        result = llm_ping(base_url, api_key, model)
        return {
            "online": bool(result.get("online")),
            "latency_ms": result.get("latency_ms"),
            "models": result.get("models", []),
            "models_count": result.get("models_count", 0),
            "model": model,
            "model_available": result.get("model_available"),
            "base_url": base_url,
            "error": result.get("error"),
        }

    # ----- static SPA (registered last) -----

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        first = full_path.split("/", 1)[0].lower()
        if first in ("api", "ws"):
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        index = static_root / "index.html"
        if not index.is_file():
            return HTMLResponse(_fallback_html(static_root))
        if full_path:
            parts = PurePosixPath(full_path.replace("\\", "/")).parts
            if ".." not in parts and not PureWindowsPath(full_path).drive:
                candidate = (static_root / Path(*parts)).resolve() if parts else static_root
                if candidate.is_relative_to(static_root.resolve()) and candidate.is_file():
                    return FileResponse(candidate)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return app
