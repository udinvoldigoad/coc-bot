"""Read-only diagnostics for the web UI: ADB device, LLM (9Router) ping, calibration.

NOTHING here sends input to the phone: only `adb devices -l`, `wm size`/`dumpsys`
(via `ADBDevice.screen_size()`) and `screencap` (via `ADBDevice.screenshot()`).
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ADB_DEVICES_TIMEOUT_S = 4.0
LLM_PING_TIMEOUT_S = 3.0
SCREENSHOT_MIN_INTERVAL_S = 1.5
SCREENSHOT_FORCE_INTERVAL_S = 1.0
SCREENSHOT_MAX_WIDTH = 1280
SCREENSHOT_JPEG_QUALITY = 82
MAX_MODELS_LISTED = 200

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


def _default_device_factory(serial: str | None) -> Any:
    from device.adb import ADBDevice

    return ADBDevice(serial=serial)


# ---------- ADB ----------

def parse_adb_devices(output: str) -> list[dict[str, str]]:
    """Parse `adb devices -l` output -> [{serial, state, model, product, transport_id}]."""
    devices: list[dict[str, str]] = []
    for line in output.splitlines():
        line = line.strip()
        if not line or line.startswith("List of devices") or line.startswith("*"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        info = {"serial": parts[0], "state": parts[1], "model": "", "product": "", "transport_id": ""}
        for token in parts[2:]:
            if ":" in token:
                k, v = token.split(":", 1)
                if k in ("model", "product", "transport_id"):
                    info[k] = v
        devices.append(info)
    return devices


def check_adb(
    *,
    adb_path: str = "adb",
    serial: str | None = None,
    timeout_s: float = ADB_DEVICES_TIMEOUT_S,
    device_factory: Callable[[str | None], Any] = _default_device_factory,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> dict[str, Any]:
    """Status: "ready" | "portrait" | "disconnected" | "adb_missing" (read-only)."""
    result: dict[str, Any] = {
        "status": "disconnected", "serial": None, "devices": [], "width": None, "height": None,
        "orientation": None, "error": None,
    }
    if which(adb_path) is None:
        result.update(status="adb_missing", error="adb tidak ditemukan di PATH")
        return result
    try:
        proc = run([adb_path, "devices", "-l"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                   timeout=timeout_s, check=False, creationflags=_NO_WINDOW)
    except FileNotFoundError:
        result.update(status="adb_missing", error="adb tidak ditemukan")
        return result
    except subprocess.TimeoutExpired:
        result["error"] = f"adb devices timeout ({timeout_s:g}s)"
        return result
    except OSError as exc:
        result["error"] = f"adb gagal dijalankan: {exc}"
        return result
    out = (proc.stdout or b"").decode("utf-8", errors="replace")
    devices = parse_adb_devices(out)
    result["devices"] = devices
    ready = [d for d in devices if d["state"] == "device"]
    if serial:
        ready = [d for d in ready if d["serial"] == serial]
    if not ready:
        other = [d for d in devices if d["state"] != "device"]
        if serial and not any(d["serial"] == serial for d in devices):
            result["error"] = f"device {serial} tidak terhubung"
        elif other:
            result["error"] = f"device {other[0]['serial']} berstatus {other[0]['state']}"
        else:
            result["error"] = "tidak ada device terhubung"
        return result
    chosen = ready[0]["serial"]
    result["serial"] = chosen
    try:
        width, height = device_factory(chosen).screen_size()
    except Exception as exc:  # device connected but size query failed
        result.update(status="disconnected", error=f"gagal membaca ukuran layar: {exc}")
        return result
    orientation = "landscape" if width >= height else "portrait"
    result.update(width=int(width), height=int(height), orientation=orientation,
                  status="ready" if orientation == "landscape" else "portrait")
    if orientation == "portrait":
        result["error"] = "Buka Clash of Clans dulu"
    return result


# ---------- LLM ----------

def ping_llm(
    base_url: str,
    api_key: str = "",
    model: str = "",
    *,
    timeout_s: float = LLM_PING_TIMEOUT_S,
    transport: Any = None,
) -> dict[str, Any]:
    """GET `{base_url}/models`; never echoes the API key."""
    import httpx

    base_url = (base_url or "").strip()
    result: dict[str, Any] = {
        "online": False, "base_url": base_url, "model": model or "", "latency_ms": None,
        "models_count": 0, "models": [], "model_available": None, "status_code": None, "error": None,
    }
    if not base_url:
        result["error"] = "LLM_BASE_URL belum diisi"
        return result
    if not base_url.startswith(("http://", "https://")):
        result["error"] = "LLM_BASE_URL harus diawali http:// atau https://"
        return result
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    url = base_url.rstrip("/") + "/models"
    started = time.perf_counter()
    try:
        kwargs: dict[str, Any] = {"timeout": timeout_s, "follow_redirects": False}
        if transport is not None:
            kwargs["transport"] = transport
        with httpx.Client(**kwargs) as client:
            resp = client.get(url, headers=headers)
    except httpx.TimeoutException:
        result["error"] = f"timeout ({timeout_s:g}s) menghubungi {url}"
        return result
    except httpx.HTTPError as exc:
        result["error"] = f"{type(exc).__name__}: tidak bisa terhubung ke {url}"
        return result
    result["latency_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
    result["status_code"] = resp.status_code
    if resp.status_code >= 400:
        result["error"] = f"HTTP {resp.status_code} dari {url}"
        return result
    models: list[str] = []
    try:
        payload = resp.json()
        data = payload.get("data") if isinstance(payload, dict) else payload
        if isinstance(data, list):
            for entry in data:
                mid = entry.get("id") if isinstance(entry, dict) else entry
                if isinstance(mid, str):
                    models.append(mid)
    except (ValueError, json.JSONDecodeError):
        pass
    result.update(online=True, models_count=len(models), models=models[:MAX_MODELS_LISTED])
    if model:
        result["model_available"] = model in models if models else None
    return result


# ---------- Calibration ----------

def _count_manifest_templates(path: Path, *, require_approved: bool = True) -> int:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    if not isinstance(data, dict):
        return 0
    if require_approved and data.get("approved") is not True:
        return 0
    templates = data.get("templates")
    return len(templates) if isinstance(templates, (list, dict)) else 0


def calibration_status(repo_root: Path | str) -> dict[str, Any]:
    root = Path(repo_root)
    status: dict[str, Any] = {
        "hv_ui": False, "bb_ui": False, "bb_swap": False, "bb_swap_targets": 0,
        "bb_buildings_count": 0, "hv_buildings_count": 0,
        "uiautomator2_installed": importlib.util.find_spec("uiautomator2") is not None,
        "notification_guard": True, "errors": [],
    }
    # HV: language-free result-screen templates (vision/templates/result).
    try:
        from vision import config as vconfig

        result_dir = Path(vconfig.RESULT_TEMPLATE_DIR)
        status["hv_ui"] = any((result_dir / name).is_file()
                              for name in (vconfig.RESULT_ICON_TEMPLATE, vconfig.RESULT_RIBBON_TEMPLATE))
        bdir = Path(vconfig.TEMPLATE_DIR) / vconfig.BUILDING_TEMPLATE_SUBDIR
        count = _count_manifest_templates(bdir / vconfig.LABELS_NAME)
        if not count and bdir.is_dir():
            count = sum(1 for _ in bdir.glob("*.png"))
        status["hv_buildings_count"] = count
    except Exception as exc:
        status["errors"].append(f"vision: {exc}")
    try:
        from builder_base import ui_config

        status["bb_ui"] = bool(ui_config.BB_UI_CALIBRATED)
        status["bb_buildings_count"] = _count_manifest_templates(
            Path(ui_config.BB_BUILDING_TEMPLATE_DIR) / ui_config.BB_MANIFEST_NAME)
    except Exception as exc:
        status["errors"].append(f"bb_ui: {exc}")
    try:
        from builder_base import swapper

        manifest = swapper.load_swap_manifest()
        status["bb_swap_targets"] = len(manifest["targets"]) if manifest else 0
        status["bb_swap"] = bool(swapper.BB_SWAP_CALIBRATED) and manifest is not None
    except Exception as exc:
        status["errors"].append(f"bb_swap: {exc}")
    # Notification-banner guard is always active in both pipelines (HV + BB).
    status["notification_guard"] = True
    status["notification_guard_module"] = (root / "builder_base" / "notification_guard.py").is_file()
    return status


# ---------- Screenshot mirror ----------

class DeviceUnavailableError(RuntimeError):
    """No device / screencap failed (HTTP 503)."""


@dataclass
class Snapshot:
    jpeg: bytes
    width: int
    height: int
    captured_at: str
    monotonic: float


def encode_jpeg(frame: Any, *, max_width: int = SCREENSHOT_MAX_WIDTH,
                quality: int = SCREENSHOT_JPEG_QUALITY) -> bytes:
    import cv2

    h, w = frame.shape[:2]
    if w > max_width:
        new_h = max(1, round(h * max_width / w))
        frame = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("encode JPEG gagal")
    return buf.tobytes()


class ScreenshotMirror:
    """Rate-limited, cached, read-only screenshot source (one capture at a time)."""

    def __init__(
        self,
        device_factory: Callable[[str | None], Any] = _default_device_factory,
        *,
        min_interval_s: float = SCREENSHOT_MIN_INTERVAL_S,
        force_interval_s: float = SCREENSHOT_FORCE_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._factory = device_factory
        self.min_interval_s = min_interval_s
        self.force_interval_s = force_interval_s
        self._clock = clock
        self._lock = threading.Lock()
        self._last: Snapshot | None = None
        self._last_error: tuple[float, str] | None = None
        self._device: Any = None
        self._device_serial: str | None = None

    def _get_device(self, serial: str | None) -> Any:
        if self._device is None or self._device_serial != serial:
            self._device = self._factory(serial)
            self._device_serial = serial
        return self._device

    def get(self, *, force: bool = False, serial: str | None = None) -> tuple[Snapshot, bool]:
        """Return (snapshot, from_cache). Raises `DeviceUnavailableError`."""
        interval = self.force_interval_s if force else self.min_interval_s
        with self._lock:
            now = self._clock()
            if self._last is not None and now - self._last.monotonic < interval:
                return self._last, True
            if self._last_error is not None and now - self._last_error[0] < interval:
                raise DeviceUnavailableError(self._last_error[1])
            try:
                frame = self._get_device(serial).screenshot()
                if frame is None or getattr(frame, "ndim", 0) < 2 or frame.size == 0:
                    raise RuntimeError("screenshot kosong")
                jpeg = encode_jpeg(frame)
            except Exception as exc:
                self._device = None  # reconnect next time
                msg = f"device tidak tersedia: {exc}"
                self._last_error = (now, msg)
                raise DeviceUnavailableError(msg) from exc
            h, w = frame.shape[:2]
            self._last_error = None
            self._last = Snapshot(jpeg=jpeg, width=int(w), height=int(h),
                                  captured_at=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                                  monotonic=now)
            return self._last, False
