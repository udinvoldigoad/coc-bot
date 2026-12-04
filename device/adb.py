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


def pinch_in_points(width: int, height: int) -> tuple[Point, Point, Point, Point]:
    """Return (p1_start, p2_start, p1_end, p2_end) for a 2-finger pinch-in.

    Coordinates are fractions of the current screen size, mirrored around the
    centre, and clamped into the safe battlefield band (below the top HUD and
    above the troop bar) so no finger lands on UI.
    """
    if width <= 0 or height <= 0:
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

    def _run(self, *args: str) -> subprocess.CompletedProcess[bytes]:
        command = self._adb_command(*args)
        try:
            return subprocess.run(
                command,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"ADB command failed ({' '.join(command)}): {detail or exc}"
            ) from exc

    def screenshot(self) -> Image:
        result = self._run(*SCREENCAP_RAW_ARGS)
        frame = self._decode_raw_screenshot(result.stdout)
        if frame is not None:
            self._last_screen_size = (frame.shape[1], frame.shape[0])
            return frame

        logger.warning("ADB raw screencap had an unknown format or size; falling back to PNG")
        result = self._run(*SCREENCAP_PNG_ARGS)
        frame = cv2.imdecode(np.frombuffer(result.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("ADB screencap returned invalid PNG data")
        self._last_screen_size = (frame.shape[1], frame.shape[0])
        return frame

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
        self._run("shell", "input", "tap", str(x), str(y))

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 300,
    ) -> None:
        self._run(
            "shell", "input", "swipe",
            str(x1), str(y1), str(x2), str(y2), str(duration_ms),
        )

    def pan(self, dx: int, dy: int) -> None:
        width, height = self.screen_size()
        if abs(dx) >= width or abs(dy) >= height:
            raise ValueError(f"pan distance ({dx}, {dy}) exceeds screen size {(width, height)}")
        x1 = min(max(width // 2, max(0, -dx)), width - 1 - max(0, dx))
        y1 = min(max(height // 2, max(0, -dy)), height - 1 - max(0, dy))
        logger.debug("Panning by (%s, %s) pixels with a slow swipe", dx, dy)
        self.swipe(x1, y1, x1 + dx, y1 + dy, duration_ms=PAN_DURATION_MS)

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
            raise RuntimeError(
                f"Koneksi uiautomator2 gagal: {exc}; {ZOOM_OUT_MANUAL_MESSAGE}"
            ) from exc
        return self._u2_device

    def zoom_out(self) -> None:
        """Zoom the game camera out with a real 2-finger pinch-in (non-root).

        Uses uiautomator2 `UiObject.gesture(start1, start2, end1, end2, steps)`
        (verified on uiautomator2 3.9.0). Never falls back to a 1-finger swipe,
        which would pan the camera instead of zooming out.
        """
        client = self._multi_touch_client()
        width, height = self.screen_size()
        p1_start, p2_start, p1_end, p2_end = pinch_in_points(width, height)
        logger.debug(
            "Pinch-in zoom out %sx: %s,%s -> %s,%s",
            ZOOM_OUT_REPEATS, p1_start, p2_start, p1_end, p2_end,
        )
        try:
            for _ in range(ZOOM_OUT_REPEATS):
                client().gesture(p1_start, p2_start, p1_end, p2_end, steps=ZOOM_OUT_STEPS)
        except Exception as exc:
            self._u2_device = None  # drop a possibly stale connection
            logger.warning("Gesture pinch-in gagal (%s); %s", exc, ZOOM_OUT_MANUAL_MESSAGE)
            raise RuntimeError(f"Gesture pinch-in gagal: {exc}; {ZOOM_OUT_MANUAL_MESSAGE}") from exc
        time.sleep(ZOOM_OUT_SETTLE_S)
