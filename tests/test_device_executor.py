import cv2
import numpy as np
import pytest

from core.contracts import Action, ArmySlot, BattlePlan
from core.fakes import FakeDevice
from device import ADBDevice
from executor import Executor


def test_adb_screenshot_decodes_png_without_shell_redirection(monkeypatch):
    encoded = cv2.imencode(".png", np.full((2, 3, 3), 127, dtype=np.uint8))[1].tobytes()
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return type("Result", (), {"stdout": encoded})()

    monkeypatch.setattr("device.adb.subprocess.run", run)
    frame = ADBDevice(serial="device-1").screenshot()

    assert frame.shape == (2, 3, 3)
    assert calls[0][0] == ["adb", "-s", "device-1", "exec-out", "screencap", "-p"]
    assert calls[0][1]["check"] is True
    assert "shell" not in calls[0][1]


@pytest.mark.parametrize(
    ("frame_shape", "expected"),
    [
        ((2400, 1080, 3), (1080, 2400)),
        ((1080, 2400, 3), (2400, 1080)),
    ],
)
def test_adb_screen_size_matches_current_screenshot(monkeypatch, frame_shape, expected):
    frame = np.zeros(frame_shape, dtype=np.uint8)
    monkeypatch.setattr(ADBDevice, "screenshot", lambda self: frame)
    assert ADBDevice().screen_size() == expected


def test_zoom_out_requires_manual_zoom(caplog):
    with pytest.raises(NotImplementedError, match="manual"):
        ADBDevice().zoom_out()
    assert "WARNING" in caplog.text


def test_executor_live_taps_ready_slots_at_action_times(monkeypatch):
    army = [
        ArmySlot("ready", "troop", 2, (10, 20)),
        ArmySlot("disabled", "hero", 1, (30, 40), ready=False),
    ]
    plan = BattlePlan([
        Action(0, "deploy", "ready", (50, 60), count=2),
        Action(100, "hero_ability", "disabled"),
    ])
    times = iter([0.0, 0.0, 0.0])
    sleeps = []
    monkeypatch.setattr("executor.executor.time.monotonic", lambda: next(times))
    monkeypatch.setattr("executor.executor.time.sleep", sleeps.append)
    device = FakeDevice()

    Executor().execute(plan, army, device, dry_run=False)

    assert device.taps == [(10, 20), (50, 60), (50, 60)]
    assert sleeps == [pytest.approx(0.1)]


def test_executor_dry_run_writes_overlay_without_tapping(tmp_path):
    army = [
        ArmySlot("ready", "troop", 1, (10, 20)),
        ArmySlot("disabled", "troop", 1, (30, 40), ready=False),
    ]
    plan = BattlePlan([
        Action(0, "deploy", "ready", (50, 60)),
        Action(100, "deploy", "disabled", (70, 80)),
    ])
    device = FakeDevice(screen_size=(100, 100))

    Executor(tmp_path).execute(plan, army, device)

    output = tmp_path / "battle_plan_overlay.png"
    overlay = cv2.imread(str(output))
    assert overlay is not None
    assert device.taps == []
    assert [call.name for call in device.calls] == ["screenshot"]
    assert np.any(overlay[18:23, 20:24] != 0)
    assert np.all(overlay[35:46, 25:36] == 0)
