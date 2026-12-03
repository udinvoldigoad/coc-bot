from __future__ import annotations

import logging
import re
import subprocess

import cv2
import numpy as np

from core.contracts import Image

from .config import PAN_DURATION_MS

logger = logging.getLogger(__name__)


class ADBDevice:
    """Device implementation backed by the Android Debug Bridge."""

    def __init__(self, serial: str | None = None, adb_path: str = "adb") -> None:
        self.serial = serial
        self.adb_path = adb_path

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
        result = self._run("exec-out", "screencap", "-p")
        frame = cv2.imdecode(np.frombuffer(result.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("ADB screencap returned invalid PNG data")
        return frame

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
        output = self._run("shell", "wm", "size").stdout.decode(
            "utf-8", errors="replace"
        )
        sizes = re.findall(r"(?:Physical|Override) size:\s*(\d+)x(\d+)", output)
        if not sizes:
            raise RuntimeError(f"Could not parse screen size from `adb shell wm size`: {output!r}")
        width, height = sizes[-1]
        return int(width), int(height)

    def zoom_out(self) -> None:
        message = "Zoom out belum diimplementasikan; silakan zoom out secara manual di game."
        logger.warning(message)
        raise NotImplementedError(message)
