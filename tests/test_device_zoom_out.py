"""Offline tests for ADBDevice.zoom_out(): no real adb / uiautomator2 connection."""

import builtins
import math

import cv2
import numpy as np
import pytest

from device import ADBDevice
from device import adb as adb_module
from device.config import ZOOM_OUT_REPEATS, ZOOM_OUT_SETTLE_S, ZOOM_OUT_STEPS

ARMY_BAR_Y_FRACTION = 0.78
TOP_HUD_Y_FRACTION = 0.18


class FakeUiObject:
    def __init__(self, gestures, fail=False):
        self.gestures = gestures
        self.fail = fail

    def gesture(self, start1, start2, end1, end2, steps=100):
        if self.fail:
            raise OSError("jsonrpc broken")
        self.gestures.append((start1, start2, end1, end2, steps))


class FakeU2Device:
    def __init__(self, fail=False):
        self.gestures = []
        self.fail = fail

    def __call__(self, **selector):
        return FakeUiObject(self.gestures, self.fail)


class FakeConnect:
    def __init__(self, device=None, error=None):
        self.device = device or FakeU2Device()
        self.error = error
        self.serials = []

    def __call__(self, serial):
        self.serials.append(serial)
        if self.error is not None:
            raise self.error
        return self.device


@pytest.fixture(autouse=True)
def no_real_io(monkeypatch):
    def forbidden_run(*args, **kwargs):
        raise AssertionError(f"real subprocess call: {args}")

    monkeypatch.setattr("device.adb.subprocess.run", forbidden_run)
    sleeps = []
    monkeypatch.setattr("device.adb.time.sleep", sleeps.append)
    return sleeps


def make_device(size=(2400, 1080), **kwargs):
    device = ADBDevice(**kwargs)
    device._last_screen_size = size
    return device


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


@pytest.mark.parametrize("size", [(2400, 1080), (1600, 720), (1280, 720), (2000, 1000)])
def test_pinch_points_shrink_and_stay_in_safe_area(size):
    width, height = size
    p1s, p2s, p1e, p2e = adb_module.pinch_in_points(width, height)
    assert dist(p1e, p2e) < dist(p1s, p2s)  # pinch-IN = zoom out
    for x, y in (p1s, p2s, p1e, p2e):
        assert 0 <= x < width
        assert TOP_HUD_Y_FRACTION * height < y < ARMY_BAR_Y_FRACTION * height
    # fingers move towards each other on both axes
    assert p1s[0] < p1e[0] < p2e[0] < p2s[0]
    assert p1s[1] < p1e[1] < p2e[1] < p2s[1]


def test_pinch_points_scale_with_screen():
    big = adb_module.pinch_in_points(2400, 1080)
    small = adb_module.pinch_in_points(1200, 540)
    for (bx, by), (sx, sy) in zip(big, small):
        assert abs(bx - 2 * sx) <= 2 and abs(by - 2 * sy) <= 2


def test_zoom_out_runs_repeated_pinch_and_caches_connection(no_real_io):
    connect = FakeConnect()
    device = make_device(u2_connect=connect)
    device.zoom_out()
    device.zoom_out()

    assert connect.serials == [None]
    assert device._u2_device is connect.device
    gestures = connect.device.gestures
    assert len(gestures) == 2 * ZOOM_OUT_REPEATS
    expected = adb_module.pinch_in_points(2400, 1080)
    for g in gestures:
        assert g[:4] == expected
        assert g[4] == ZOOM_OUT_STEPS
    assert no_real_io == [ZOOM_OUT_SETTLE_S, ZOOM_OUT_SETTLE_S]


def test_zoom_out_passes_serial_to_connect():
    connect = FakeConnect()
    make_device(serial="emulator-5554", u2_connect=connect).zoom_out()
    assert connect.serials == ["emulator-5554"]


def test_zoom_out_without_uiautomator2_raises_not_implemented(monkeypatch, caplog):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "uiautomator2":
            raise ImportError("No module named 'uiautomator2'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    device = make_device()
    with pytest.raises(NotImplementedError, match="zoom out manual"):
        device.zoom_out()
    assert "WARNING" in caplog.text
    assert device._u2_device is None


def test_zoom_out_connect_failure_raises_runtime_error(caplog, no_real_io):
    connect = FakeConnect(error=ConnectionError("no device"))
    device = make_device(u2_connect=connect)
    with pytest.raises(RuntimeError, match="zoom out manual"):
        device.zoom_out()
    assert "WARNING" in caplog.text
    assert device._u2_device is None
    assert no_real_io == []


def test_zoom_out_gesture_failure_raises_and_drops_cache(caplog, no_real_io):
    connect = FakeConnect(device=FakeU2Device(fail=True))
    device = make_device(u2_connect=connect)
    with pytest.raises(RuntimeError, match="zoom out manual"):
        device.zoom_out()
    assert "WARNING" in caplog.text
    assert device._u2_device is None
    assert no_real_io == []
    # next attempt reconnects instead of reusing the broken client
    with pytest.raises(RuntimeError):
        device.zoom_out()
    assert len(connect.serials) == 2


def test_normal_device_use_never_connects_uiautomator2(monkeypatch):
    connect = FakeConnect()
    encoded = cv2.imencode(".png", np.zeros((4, 6, 3), dtype=np.uint8))[1].tobytes()
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        stdout = b"bad raw" if command[-1] == "screencap" else encoded
        return type("Result", (), {"stdout": stdout})()

    monkeypatch.setattr("device.adb.subprocess.run", run)
    device = ADBDevice(serial="abc", u2_connect=connect)
    device.screenshot()
    device.tap(1, 2)
    device.swipe(1, 2, 3, 4)
    assert connect.serials == []
    assert device._u2_device is None
    assert all("uiautomator" not in " ".join(c) for c in commands)


@pytest.mark.parametrize("bad_size", [(0, 1080), (2400, 0), (-10, 720), (1, 1080), (2400, 1), (1, 1)])
def test_pinch_points_rejects_dimensions_under_two(bad_size):
    with pytest.raises(ValueError, match="invalid screen size"):
        adb_module.pinch_in_points(*bad_size)
    assert len(adb_module.pinch_in_points(2, 2)) == 4


def test_zoom_out_reconnects_once_when_cached_client_gesture_fails(caplog, no_real_io):
    stale = FakeU2Device(fail=False)
    fresh = FakeU2Device(fail=False)
    clients = iter([stale, fresh])
    serials = []

    def connect(serial):
        serials.append(serial)
        return next(clients)

    device = make_device(serial="dev-stale", u2_connect=connect)
    device.zoom_out()
    assert device._u2_device is stale

    # Cached uiautomator2 session goes stale before next zoom_out().
    stale.fail = True
    device.zoom_out()

    assert serials == ["dev-stale", "dev-stale"]
    assert device._u2_device is fresh
    assert len(fresh.gestures) == ZOOM_OUT_REPEATS
    assert no_real_io == [ZOOM_OUT_SETTLE_S, ZOOM_OUT_SETTLE_S]


def test_zoom_out_cached_reconnect_still_raises_if_retry_also_fails(no_real_io):
    stale = FakeU2Device(fail=True)
    broken_fresh = FakeU2Device(fail=True)
    clients = iter([broken_fresh])
    serials = []

    def connect(serial):
        serials.append(serial)
        return next(clients)

    device = make_device(serial="dev-broken", u2_connect=connect)
    device._u2_device = stale

    with pytest.raises(RuntimeError, match="zoom out manual"):
        device.zoom_out()

    assert serials == ["dev-broken"]
    assert device._u2_device is None
    assert no_real_io == []
