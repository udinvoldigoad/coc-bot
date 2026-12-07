"""Zoom-out resilience (T59): klasifikasi error fail-fast vs transient, offline tanpa adb/u2."""

from __future__ import annotations

import pytest

from device import ADBDevice
from device import adb as adb_module
from device import config


class _FailingUiObject:
    def gesture(self, *args, **kwargs):
        raise OSError("jsonrpc broken")


class _RecordingUiObject:
    def __init__(self, gestures):
        self.gestures = gestures

    def gesture(self, start1, start2, end1, end2, steps=100):
        self.gestures.append((start1, start2, end1, end2, steps))


class _U2:
    def __init__(self, fail=False):
        self.fail = fail
        self.gestures = []

    def __call__(self, **selector):
        return _FailingUiObject() if self.fail else _RecordingUiObject(self.gestures)


@pytest.fixture(autouse=True)
def no_real_io(monkeypatch):
    def forbidden_run(*args, **kwargs):
        raise AssertionError(f"real subprocess call: {args}")

    monkeypatch.setattr("device.adb.subprocess.run", forbidden_run)
    sleeps = []
    monkeypatch.setattr("device.adb.time.sleep", sleeps.append)
    return sleeps


def make_device(connect):
    device = ADBDevice(u2_connect=connect)
    device._last_screen_size = (2400, 1080)
    return device


def test_connect_failure_raises_fail_fast_runtime_error(no_real_io):
    def connect(serial):
        raise ConnectionError("no device")

    device = make_device(connect)
    with pytest.raises(adb_module.ZoomOutUnavailableError, match="zoom out manual") as info:
        device.zoom_out()
    assert isinstance(info.value, RuntimeError)  # kompatibel dengan pemanggil lama
    assert adb_module.is_zoom_fail_fast(info.value)
    assert no_real_io == []


def test_gesture_failure_is_transient_not_fail_fast(no_real_io):
    device = make_device(lambda serial: _U2(fail=True))
    with pytest.raises(RuntimeError, match="zoom out manual") as info:
        device.zoom_out()
    assert not isinstance(info.value, adb_module.ZoomOutUnavailableError)
    assert not adb_module.is_zoom_fail_fast(info.value)
    assert no_real_io == []


def test_fail_fast_classification():
    assert adb_module.is_zoom_fail_fast(NotImplementedError("uiautomator2 tidak terpasang"))
    assert adb_module.is_zoom_fail_fast(adb_module.ZoomOutUnavailableError("x"))
    assert not adb_module.is_zoom_fail_fast(RuntimeError("Gesture pinch-in gagal"))
    assert not adb_module.is_zoom_fail_fast(ValueError("lain"))


def test_successful_zoom_out_repeats_and_settles_once(no_real_io):
    u2 = _U2()
    device = make_device(lambda serial: u2)
    device.zoom_out()
    assert len(u2.gestures) == config.ZOOM_OUT_REPEATS
    assert all(g[4] == config.ZOOM_OUT_STEPS for g in u2.gestures)
    assert no_real_io == [config.ZOOM_OUT_SETTLE_S]


def test_zoom_config_is_sane():
    assert config.ZOOM_OUT_REPEATS >= 1 and config.ZOOM_OUT_STEPS >= 2
    assert 0 < config.ZOOM_OUT_SETTLE_S <= 1.0
    assert 0 < config.ZOOM_OUT_RETRY_SETTLE_S <= 1.0
    start, end = config.ZOOM_OUT_START_MARGIN, config.ZOOM_OUT_END_MARGIN
    assert all(0 < s < e < 0.5 for s, e in zip(start, end))  # pinch-IN: jari mendekat ke tengah
