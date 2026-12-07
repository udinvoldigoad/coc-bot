from __future__ import annotations

import logging
import math
import re
import struct
import subprocess
import time
from typing import Any, Callable

import cv2
import numpy as np

from core.contracts import Image

from .config import (
    ADB_RETRY_DELAY_S,
    ADB_SCREENSHOT_RETRIES,
    ADB_TIMEOUT_S,
    PAN_DURATION_MS,
    SCREENCAP_HEADER_SIZES,
    SCREENCAP_PNG_ARGS,
    SCREENCAP_RAW_ARGS,
    SCREENCAP_RGBA_8888,
    ZOOM_OUT_END_MARGIN,
    ZOOM_OUT_REPEATS,
    ZOOM_OUT_SAFE_Y,
    ZOOM_OUT_SETTLE_S,
    ZOOM_OUT_START_MARGIN,
    ZOOM_OUT_STEPS,
)

Point = tuple[int, int]
ZOOM_OUT_MANUAL_MESSAGE = "zoom out otomatis gagal; silakan zoom out manual di game"


class ZoomOutUnavailableError(RuntimeError):
    """Backend multi-touch (uiautomator2) tidak tersedia: pipeline WAJIB fail-fast.

    Subclass ``RuntimeError`` agar pemanggil lama tetap kompatibel; atribut
    ``fail_fast`` memberi tahu pipeline agar tidak mencoba ``zoom_out()`` lagi.
    """

    fail_fast = True


def is_zoom_fail_fast(exc: BaseException) -> bool:
    """True bila kegagalan zoom_out() tidak layak diulang (backend tidak tersedia)."""
    return isinstance(exc, NotImplementedError) or bool(getattr(exc, "fail_fast", False))


def pinch_in_points(width: int, height: int) -> tuple[Point, Point, Point, Point]:
    """Return (p1_start, p2_start, p1_end, p2_end) for a 2-finger pinch-in.

    Coordinates are fractions of the current screen size, mirrored around the
    centre, and clamped into the safe battlefield band (below the top HUD and
    above the troop bar) so no finger lands on UI.
    """
    if width < 2 or height < 2:
        raise ValueError(f"invalid screen size {(width, height)}")
    top, bottom = ZOOM_OUT_SAFE_Y
    y_min = math.floor(top * height) + 1
    y_max = math.ceil(bottom * height) - 1

    def point(fx: float, fy: float) -> Point:
        x = min(max(int(round(fx * width)), 0), width - 1)
        y = min(max(int(round(fy * height)), y_min), y_max)
        return x, y

    sx, sy = ZOOM_OUT_START_MARGIN
    ex, ey = ZOOM_OUT_END_MARGIN
    return (
        point(sx, sy),
        point(1 - sx, 1 - sy),
        point(ex, ey),
        point(1 - ex, 1 - ey),
    )

logger = logging.getLogger(__name__)


class ADBDevice:
    """Device implementation backed by the Android Debug Bridge."""

    def __init__(
        self,
        serial: str | None = None,
        adb_path: str = "adb",
        u2_connect: Callable[[str | None], Any] | None = None,
    ) -> None:
        self.serial = serial
        self.adb_path = adb_path
        # Multi-touch backend factory; uiautomator2 is imported lazily in zoom_out().
        self._u2_connect = u2_connect
        self._u2_device: Any | None = None
        self._last_screen_size: tuple[int, int] | None = None
        self._wm_size: tuple[int, int] | None = None

    def _adb_command(self, *args: str) -> list[str]:
        command = [self.adb_path]
        if self.serial:
            command.extend(["-s", self.serial])
        command.extend(args)
        return command

    def _run(
        self,
        *args: str,
        timeout: float = ADB_TIMEOUT_S,
    ) -> subprocess.CompletedProcess[bytes]:
        command = self._adb_command(*args)
        cmd_str = " ".join(command)
        try:
            return subprocess.run(
                command,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"ADB command timed out after {timeout}s ({cmd_str})"
            ) from exc
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"ADB command failed ({cmd_str}): {detail or exc}"
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                f"ADB command could not be executed ({cmd_str}): {exc}"
            ) from exc

    def _screenshot_once(self) -> Image:
        result = self._run(*SCREENCAP_RAW_ARGS)
        frame = self._decode_raw_screenshot(result.stdout)
        if frame is not None:
            self._last_screen_size = (frame.shape[1], frame.shape[0])
            return frame

        logger.warning("ADB raw screencap had an unknown format or size; falling back to PNG")
        result = self._run(*SCREENCAP_PNG_ARGS)
        if not result.stdout:
            raise RuntimeError("ADB screencap returned empty PNG data")
        frame = cv2.imdecode(np.frombuffer(result.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise RuntimeError("ADB screencap returned invalid PNG data")
        self._last_screen_size = (frame.shape[1], frame.shape[0])
        return frame

    def screenshot(self, *, sleep: Callable[[float], None] | None = None) -> Image:
        sleep_fn = time.sleep if sleep is None else sleep
        max_retries = max(0, ADB_SCREENSHOT_RETRIES)
        for attempt in range(max_retries + 1):
            try:
                return self._screenshot_once()
            except RuntimeError as exc:
                if attempt >= max_retries:
                    raise
                logger.warning(
                    "ADB screenshot gagal (percobaan %d/%d): %s; mencoba ulang...",
                    attempt + 1,
                    max_retries + 1,
                    exc,
                )
                if ADB_RETRY_DELAY_S > 0:
                    sleep_fn(ADB_RETRY_DELAY_S)
        raise AssertionError("unreachable")

    @staticmethod
    def _decode_raw_screenshot(data: bytes) -> np.ndarray | None:
        for header_size in SCREENCAP_HEADER_SIZES:
            if len(data) < header_size:
                continue
            width, height, pixel_format = struct.unpack_from("<III", data)
            if (
                width <= 0
                or height <= 0
                or pixel_format != SCREENCAP_RGBA_8888
                or len(data) != header_size + width * height * 4
            ):
                continue
            rgba = np.frombuffer(data, dtype=np.uint8, offset=header_size).reshape(height, width, 4)
            return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        return None

    def tap(self, x: int, y: int) -> None:
        if x < 0 or y < 0:
            raise ValueError(f"tap coordinates must be non-negative, got {(x, y)}")
        self._run("shell", "input", "tap", str(x), str(y))

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 300,
    ) -> None:
        if x1 < 0 or y1 < 0 or x2 < 0 or y2 < 0:
            raise ValueError(
                f"swipe coordinates must be non-negative, got {(x1, y1)} -> {(x2, y2)}"
            )
        if duration_ms <= 0:
            raise ValueError(f"swipe duration_ms must be > 0, got {duration_ms}")
        timeout = max(ADB_TIMEOUT_S, duration_ms / 1000.0 + 5.0)
        self._run(
            "shell", "input", "swipe",
            str(x1), str(y1), str(x2), str(y2), str(duration_ms),
            timeout=timeout,
        )

    def pan(self, dx: int, dy: int) -> None:
        width, height = self.screen_size()
        if width < 2 or height < 2:
            raise ValueError(f"invalid screen size {(width, height)}")
        if abs(dx) >= width or abs(dy) >= height:
            raise ValueError(f"pan distance ({dx}, {dy}) exceeds screen size {(width, height)}")
        top, bottom = ZOOM_OUT_SAFE_Y
        y_min = min(max(int(math.ceil(top * height)), 0), height - 1)
        y_max = min(max(int(math.floor(bottom * height)), y_min), height - 1)
        y_mid = (y_min + y_max) // 2
        if dy >= 0:
            y1 = max(y_min, min(y_mid, y_max - dy))
        else:
            y1 = min(y_max, max(y_mid, y_min - dy))
        y2 = min(y_max, max(y_min, y1 + dy))
        x1 = min(max(width // 2, max(0, -dx)), width - 1 - max(0, dx))
        x2 = x1 + dx
        logger.debug("Panning by (%s, %s) pixels with a slow swipe", dx, dy)
        self.swipe(x1, y1, x2, y2, duration_ms=PAN_DURATION_MS)

    def screen_size(self) -> tuple[int, int]:
        """Return current landscape/portrait dimensions without taking a screenshot.

        Screenshot dimensions are already oriented and take precedence. Otherwise,
        cache `wm size` (including Override size) and apply the current display
        rotation from dumpsys; rotation is queried each call so orientation changes
        are reflected without repeating the size lookup.
        """
        if self._last_screen_size is not None:
            return self._last_screen_size
        if self._wm_size is None:
            result = self._run("shell", "wm", "size")
            output = result.stdout.decode("utf-8", errors="replace")
            sizes = re.findall(r"(?:Physical|Override) size:\s*(\d+)x(\d+)", output)
            if not sizes:
                raise RuntimeError(
                    f"Unable to parse screen size from `adb shell wm size`: {output.strip()}"
                )
            self._wm_size = tuple(map(int, sizes[-1]))

        result = self._run("shell", "dumpsys", "input")
        output = result.stdout.decode("utf-8", errors="replace")
        rotation_match = re.search(r"SurfaceOrientation:\s*(\d+)", output)
        if rotation_match is None:
            result = self._run("shell", "dumpsys", "window", "displays")
            output = result.stdout.decode("utf-8", errors="replace")
            rotation_match = re.search(r"mCurrentOrientation=(\d+)", output)
            if rotation_match is None:
                rotation_match = re.search(r"mRotation=(\d+)\b", output)
        if rotation_match is None:
            raise RuntimeError("Unable to determine display rotation from dumpsys")

        width, height = self._wm_size
        if int(rotation_match.group(1)) % 2:
            return height, width
        return width, height

    def _multi_touch_client(self) -> Any:
        if self._u2_device is not None:
            return self._u2_device
        connect = self._u2_connect
        if connect is None:
            try:
                import uiautomator2
            except ImportError as exc:
                logger.warning("uiautomator2 tidak terpasang; %s", ZOOM_OUT_MANUAL_MESSAGE)
                raise NotImplementedError(
                    f"uiautomator2 tidak terpasang; {ZOOM_OUT_MANUAL_MESSAGE}"
                ) from exc
            connect = uiautomator2.connect
        try:
            self._u2_device = connect(self.serial)
        except Exception as exc:
            logger.warning("Koneksi uiautomator2 gagal (%s); %s", exc, ZOOM_OUT_MANUAL_MESSAGE)
            raise ZoomOutUnavailableError(
                f"Koneksi uiautomator2 gagal: {exc}; {ZOOM_OUT_MANUAL_MESSAGE}"
            ) from exc
        return self._u2_device

    def zoom_out(self) -> None:
        """Zoom the game camera out with a real 2-finger pinch-in (non-root).

        Uses uiautomator2 `UiObject.gesture(start1, start2, end1, end2, steps)`
        (verified on uiautomator2 3.9.0). Never falls back to a 1-finger swipe,
        which would pan the camera instead of zooming out.

        Errors: ``NotImplementedError`` (uiautomator2 not installed) and
        ``ZoomOutUnavailableError`` (connection failed) mean the backend is
        unavailable and callers must not retry; a plain ``RuntimeError`` (gesture
        failed) is transient and may be retried after ``ZOOM_OUT_RETRY_SETTLE_S``.
        """
        was_cached = self._u2_device is not None
        client = self._multi_touch_client()
        width, height = self.screen_size()
        p1_start, p2_start, p1_end, p2_end = pinch_in_points(width, height)
        logger.debug(
            "Pinch-in zoom out %sx: %s,%s -> %s,%s",
            ZOOM_OUT_REPEATS, p1_start, p2_start, p1_end, p2_end,
        )
        repeats = max(1, int(ZOOM_OUT_REPEATS))
        try:
            for _ in range(repeats):
                client().gesture(p1_start, p2_start, p1_end, p2_end, steps=ZOOM_OUT_STEPS)
        except Exception as exc:
            self._u2_device = None  # drop a possibly stale connection
            if not was_cached:
                logger.warning("Gesture pinch-in gagal (%s); %s", exc, ZOOM_OUT_MANUAL_MESSAGE)
                raise RuntimeError(
                    f"Gesture pinch-in gagal: {exc}; {ZOOM_OUT_MANUAL_MESSAGE}"
                ) from exc
            logger.warning(
                "Gesture pinch-in pada koneksi cache gagal (%s); mencoba reconnect...",
                exc,
            )
            client = self._multi_touch_client()
            try:
                for _ in range(repeats):
                    client().gesture(p1_start, p2_start, p1_end, p2_end, steps=ZOOM_OUT_STEPS)
            except Exception as retry_exc:
                self._u2_device = None
                logger.warning("Gesture pinch-in gagal (%s); %s", retry_exc, ZOOM_OUT_MANUAL_MESSAGE)
                raise RuntimeError(
                    f"Gesture pinch-in gagal: {retry_exc}; {ZOOM_OUT_MANUAL_MESSAGE}"
                ) from retry_exc
        if ZOOM_OUT_SETTLE_S > 0:
            time.sleep(ZOOM_OUT_SETTLE_S)
