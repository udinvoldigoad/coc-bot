import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from device import ADBDevice


def _raw_frame(header_size: int) -> bytes:
    header = struct.pack("<III", 2, 1, 1)
    if header_size == 16:
        header += struct.pack("<I", 0)
    pixels = bytes((1, 2, 3, 255, 10, 20, 30, 40))
    return header + pixels


@pytest.mark.parametrize("header_size", [12, 16])
def test_screenshot_parses_raw_rgba_header_and_converts_to_bgr(monkeypatch, header_size):
    monkeypatch.setattr(
        ADBDevice,
        "_run",
        lambda self, *args: type("Result", (), {"stdout": _raw_frame(header_size)})(),
    )

    frame = ADBDevice().screenshot()

    assert frame.tolist() == [[[3, 2, 1], [30, 20, 10]]]


def test_screenshot_falls_back_to_png_for_unknown_raw_data(monkeypatch):
    fixture_path = Path(__file__).parent / "fixtures" / "bases" / "base_001.png"
    fixture = cv2.imread(str(fixture_path), cv2.IMREAD_COLOR)
    assert fixture is not None
    encoded, png_bytes = cv2.imencode(".png", fixture)
    assert encoded
    outputs = iter([b"not a recognized raw frame", png_bytes.tobytes()])
    calls = []

    def run(self, *args):
        calls.append(args)
        return type("Result", (), {"stdout": next(outputs)})()

    monkeypatch.setattr(ADBDevice, "_run", run)

    frame = ADBDevice().screenshot()

    assert frame.shape == fixture.shape
    assert calls == [("exec-out", "screencap"), ("exec-out", "screencap", "-p")]


def test_screen_size_uses_override_and_caches_wm_size_without_screencap(monkeypatch):
    calls = []

    def run(self, *args):
        calls.append(args)
        if args == ("shell", "wm", "size"):
            output = b"Physical size: 1080x2400\nOverride size: 1200x2600\n"
        elif args == ("shell", "dumpsys", "input"):
            output = b"SurfaceOrientation: 1\n"
        else:
            raise AssertionError(f"Unexpected ADB command: {args}")
        return type("Result", (), {"stdout": output})()

    monkeypatch.setattr(ADBDevice, "_run", run)
    monkeypatch.setattr(
        ADBDevice,
        "screenshot",
        lambda self: pytest.fail("screen_size must not call screenshot"),
    )
    device = ADBDevice()

    assert device.screen_size() == (2600, 1200)
    assert device.screen_size() == (2600, 1200)
    assert calls.count(("shell", "wm", "size")) == 1
    assert not any("screencap" in call for call in calls)
    assert calls.count(("shell", "dumpsys", "input")) == 2


def test_screen_size_uses_dimensions_of_last_screenshot(monkeypatch):
    device = ADBDevice()
    device._last_screen_size = (321, 123)
    monkeypatch.setattr(
        device,
        "_run",
        lambda *args: pytest.fail("cached screenshot size should need no ADB call"),
    )

    assert device.screen_size() == (321, 123)


def test_screen_size_reads_display_rotation_from_window_dump(monkeypatch):
    calls = []

    def run(self, *args):
        calls.append(args)
        if args == ("shell", "wm", "size"):
            output = b"Physical size: 1080x2400\n"
        elif args == ("shell", "dumpsys", "input"):
            output = b"Orientation: 3\n"
        else:
            assert args == ("shell", "dumpsys", "window", "displays")
            output = b"DisplayRotation: mRotation=3\n"
        return type("Result", (), {"stdout": output})()

    monkeypatch.setattr(ADBDevice, "_run", run)

    assert ADBDevice().screen_size() == (2400, 1080)
    assert calls == [
        ("shell", "wm", "size"),
        ("shell", "dumpsys", "input"),
        ("shell", "dumpsys", "window", "displays"),
    ]
