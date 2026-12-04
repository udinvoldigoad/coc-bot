import cv2
import numpy as np
import pytest

from core.contracts import Action, ArmySlot, BattlePlan
from core.fakes import FakeDevice
from device import ADBDevice
from executor import Executor


def test_adb_screenshot_falls_back_to_png_without_shell_redirection(monkeypatch):
    encoded = cv2.imencode(".png", np.full((2, 3, 3), 127, dtype=np.uint8))[1].tobytes()
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        stdout = b"invalid raw frame" if command[-1] == "screencap" else encoded
        return type("Result", (), {"stdout": stdout})()

    monkeypatch.setattr("device.adb.subprocess.run", run)
    frame = ADBDevice(serial="device-1").screenshot()

    assert frame.shape == (2, 3, 3)
    assert [call[0] for call in calls] == [
        ["adb", "-s", "device-1", "exec-out", "screencap"],
        ["adb", "-s", "device-1", "exec-out", "screencap", "-p"],
    ]
    assert all(call[1]["check"] is True for call in calls)
    assert all("shell" not in call[0] for call in calls)


@pytest.mark.parametrize(
    ("wm_output", "rotation", "expected"),
    [
        (b"Physical size: 1080x2400\n", b"SurfaceOrientation: 1\n", (2400, 1080)),
        (b"Physical size: 1080x2400\n", b"SurfaceOrientation: 0\n", (1080, 2400)),
    ],
)
def test_adb_screen_size_uses_wm_size_and_rotation_without_screenshot(
    monkeypatch, wm_output, rotation, expected
):
    def run(self, *args):
        if args == ("shell", "wm", "size"):
            output = wm_output
        else:
            assert args == ("shell", "dumpsys", "input")
            output = rotation
        return type("Result", (), {"stdout": output})()

    monkeypatch.setattr(ADBDevice, "_run", run)
    monkeypatch.setattr(
        ADBDevice,
        "screenshot",
        lambda self: pytest.fail("screen_size must not call screenshot"),
    )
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


def _no_wait(monkeypatch):
    sleeps = []
    monkeypatch.setattr("executor.executor.time.monotonic", lambda: 0.0)
    monkeypatch.setattr("executor.executor.time.sleep", sleeps.append)
    return sleeps


def test_executor_live_stops_at_end_and_never_taps_after(monkeypatch):
    army = [
        ArmySlot("barb", "troop", 5, (10, 20)),
        ArmySlot("bolt", "spell", 1, (30, 40)),
    ]
    plan = BattlePlan([
        Action(0, "deploy", "barb", (50, 60), count=2),
        Action(500, "end"),
        Action(600, "deploy", "barb", (70, 80)),
        Action(700, "spell", "bolt", (90, 95)),
    ])
    sleeps = _no_wait(monkeypatch)
    device = FakeDevice()

    Executor().execute(plan, army, device, dry_run=False)

    assert device.taps == [(10, 20), (50, 60), (50, 60)]
    # end must not wait for its own timestamp nor for actions after it.
    assert sleeps == []


def test_executor_live_end_first_produces_no_taps(monkeypatch):
    army = [ArmySlot("barb", "troop", 5, (10, 20))]
    plan = BattlePlan([
        Action(0, "end"),
        Action(100, "deploy", "barb", (50, 60)),
    ])
    sleeps = _no_wait(monkeypatch)
    device = FakeDevice()

    Executor().execute(plan, army, device, dry_run=False)

    assert device.taps == []
    assert sleeps == []


def test_executor_live_without_end_runs_all_actions(monkeypatch):
    army = [
        ArmySlot("barb", "troop", 5, (10, 20)),
        ArmySlot("bolt", "spell", 1, (30, 40)),
    ]
    plan = BattlePlan([
        Action(0, "deploy", "barb", (50, 60)),
        Action(0, "wait"),
        Action(0, "spell", "bolt", (90, 95)),
    ])
    _no_wait(monkeypatch)
    device = FakeDevice()

    Executor().execute(plan, army, device, dry_run=False)

    assert device.taps == [(10, 20), (50, 60), (30, 40), (90, 95)]


def test_executor_ignores_unknown_units_after_end(monkeypatch):
    army = [ArmySlot("barb", "troop", 5, (10, 20))]
    plan = BattlePlan([
        Action(0, "deploy", "barb", (50, 60)),
        Action(100, "end"),
        Action(200, "deploy", "ghost", (70, 80)),
    ])
    _no_wait(monkeypatch)
    device = FakeDevice()

    Executor().execute(plan, army, device, dry_run=False)

    assert device.taps == [(10, 20), (50, 60)]


def test_tap_points_stop_at_end():
    slots = {"barb": ArmySlot("barb", "troop", 5, (10, 20))}
    plan = BattlePlan([
        Action(0, "deploy", "barb", (50, 60)),
        Action(100, "end"),
        Action(200, "deploy", "barb", (70, 80)),
    ])

    assert Executor._tap_points(plan, slots) == [(10, 20), (50, 60)]
    assert Executor._tap_points(BattlePlan([Action(0, "end")]), slots) == []


def test_executor_dry_run_overlay_omits_points_after_end(tmp_path):
    army = [ArmySlot("barb", "troop", 5, (10, 20))]
    plan = BattlePlan([
        Action(0, "deploy", "barb", (50, 60)),
        Action(100, "end"),
        Action(200, "deploy", "barb", (80, 80)),
    ])
    device = FakeDevice(screen_size=(100, 100))

    Executor(tmp_path).execute(plan, army, device)

    overlay = cv2.imread(str(tmp_path / "battle_plan_overlay.png"))
    assert overlay is not None
    assert device.taps == []
    # marker before end is drawn
    assert np.any(overlay[18:23, 20:24] != 0)
    # no marker at all around the point after end
    assert np.all(overlay[72:89, 72:89] == 0)
