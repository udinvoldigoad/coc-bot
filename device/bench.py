"""Read-only ADB screenshot and display-size microbenchmark."""

from __future__ import annotations

import argparse
import statistics
import time

import cv2
import numpy as np

from .adb import ADBDevice
from .config import SCREENCAP_PNG_ARGS


def _measure(label: str, iterations: int, operation) -> None:
    durations = []
    for _ in range(iterations):
        started = time.perf_counter()
        operation()
        durations.append((time.perf_counter() - started) * 1000)
    print(
        f"{label}: avg={statistics.mean(durations):.2f} ms "
        f"median={statistics.median(durations):.2f} ms (n={iterations})"
    )


def _png_screenshot(device: ADBDevice) -> None:
    result = device._run(*SCREENCAP_PNG_ARGS)
    frame = cv2.imdecode(np.frombuffer(result.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("ADB screencap returned invalid PNG data")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", "--iterations", type=int, default=10)
    parser.add_argument("--serial")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be greater than zero")

    device = ADBDevice(serial=args.serial)
    _measure("screen_size", args.iterations, device.screen_size)
    _measure("PNG screenshot (previous path)", args.iterations, lambda: _png_screenshot(device))
    _measure("Raw screenshot", args.iterations, device.screenshot)


if __name__ == "__main__":
    main()
