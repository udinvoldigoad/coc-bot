import logging
import sys
from pathlib import Path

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


def test_zoom_out_requires_manual_zoom(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "uiautomator2", None)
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
    device = FakeDevice()

    Executor().execute(plan, army, device, dry_run=False, sleep=sleeps.append)

    assert device.taps == [(10, 20), (50, 60), (50, 60)]
    assert sleeps == pytest.approx([0.08, 0.06, 0.1])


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
    monkeypatch.setattr("executor.executor.SLOT_SELECT_DELAY_MS", 0)
    monkeypatch.setattr("executor.executor.REPEAT_TAP_DELAY_MS", 0)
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

    Executor().execute(plan, army, device, dry_run=False, sleep=sleeps.append)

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

    Executor().execute(plan, army, device, dry_run=False, sleep=sleeps.append)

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
    sleeps = _no_wait(monkeypatch)
    device = FakeDevice()

    Executor().execute(plan, army, device, dry_run=False, sleep=sleeps.append)

    assert device.taps == [(10, 20), (50, 60), (30, 40), (90, 95)]


def test_executor_ignores_unknown_units_after_end(monkeypatch):
    army = [ArmySlot("barb", "troop", 5, (10, 20))]
    plan = BattlePlan([
        Action(0, "deploy", "barb", (50, 60)),
        Action(100, "end"),
        Action(200, "deploy", "ghost", (70, 80)),
    ])
    sleeps = _no_wait(monkeypatch)
    device = FakeDevice()

    Executor().execute(plan, army, device, dry_run=False, sleep=sleeps.append)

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


@pytest.mark.parametrize("action_type", ["deploy", "spell"])
def test_executor_settles_slot_then_spaces_three_target_taps(monkeypatch, action_type):
    monkeypatch.setattr("executor.executor.time.monotonic", lambda: 0.0)
    monkeypatch.setattr("executor.executor.SLOT_SELECT_DELAY_MS", 125)
    monkeypatch.setattr("executor.executor.REPEAT_TAP_DELAY_MS", 75)
    events = []
    device = FakeDevice()
    monkeypatch.setattr(device, "tap", lambda *pos: events.append(("tap", pos)))
    army = [ArmySlot("lightning", "spell", 3, (10, 20))]
    plan = BattlePlan([
        Action(0, action_type, "lightning", (50, 60), count=3),
        Action(1000, "end"),
        Action(2000, "spell", "lightning", (70, 80)),
    ])

    Executor().execute(
        plan, army, device, dry_run=False,
        sleep=lambda seconds: events.append(("sleep", seconds)),
    )

    assert events == [
        ("tap", (10, 20)), ("sleep", 0.125),
        ("tap", (50, 60)), ("sleep", 0.075),
        ("tap", (50, 60)), ("sleep", 0.075),
        ("tap", (50, 60)),
    ]
    assert all(call.name != "screenshot" for call in device.calls)


@pytest.mark.parametrize("action_type", ["hero_ability", "end"])
def test_executor_hero_and_end_have_no_settle_sleep(monkeypatch, action_type):
    monkeypatch.setattr("executor.executor.time.monotonic", lambda: 0.0)
    device = FakeDevice()
    sleeps = []
    army = [ArmySlot("hero", "hero", 1, (10, 20))]
    plan = BattlePlan([Action(0, action_type, "hero"), Action(500, "end")])

    Executor().execute(plan, army, device, dry_run=False, sleep=sleeps.append)

    assert sleeps == []
    assert device.taps == ([(10, 20)] if action_type == "hero_ability" else [])


@pytest.mark.parametrize("delay_ms", [0, -1])
def test_executor_nonpositive_delays_are_disabled(monkeypatch, delay_ms):
    monkeypatch.setattr("executor.executor.time.monotonic", lambda: 0.0)
    monkeypatch.setattr("executor.executor.SLOT_SELECT_DELAY_MS", delay_ms)
    monkeypatch.setattr("executor.executor.REPEAT_TAP_DELAY_MS", delay_ms)
    device = FakeDevice()
    sleeps = []
    army = [ArmySlot("lightning", "spell", 3, (10, 20))]

    Executor().execute(
        BattlePlan([Action(0, "spell", "lightning", (50, 60), count=3)]),
        army, device, dry_run=False, sleep=sleeps.append,
    )

    assert sleeps == []
    assert device.taps == [(10, 20)] + [(50, 60)] * 3


@pytest.mark.parametrize("dry_run", [True, False])
def test_executor_supplied_frame_overlay_and_live_audit(
    monkeypatch, tmp_path, caplog, dry_run
):
    frame = cv2.imread(str(Path(__file__).parent / "fixtures/bases/base_001.png"))
    assert frame is not None
    original = frame.copy()
    device = FakeDevice()
    monkeypatch.setattr(device, "screenshot", lambda: pytest.fail("unexpected screenshot"))
    monkeypatch.setattr("executor.executor.time.monotonic", lambda: 0.0)
    output = tmp_path / "battle_plan_overlay.png"
    taps = []

    def tap(*pos):
        assert output.is_file(), "overlay must be saved before first tap"
        taps.append(pos)

    monkeypatch.setattr(device, "tap", tap)
    army = [ArmySlot("lightning", "spell", 3, (100, 100))]
    plan = BattlePlan([
        Action(0, "spell", "lightning", (500, 400), count=3, note="AD center"),
        Action(500, "end"),
    ])
    sleeps = []

    with caplog.at_level(logging.INFO):
        Executor(tmp_path).execute(
            plan, army, device, dry_run=dry_run, frame=frame, sleep=sleeps.append,
        )

    overlay = cv2.imread(str(output))
    assert overlay is not None
    assert np.array_equal(frame, original)
    assert not np.array_equal(overlay, original)
    if dry_run:
        assert taps == []
        assert sleeps == []
    else:
        assert taps == [(100, 100)] + [(500, 400)] * 3
        assert sleeps == pytest.approx([0.08, 0.06, 0.06])
        assert (
            "Executed action at t=0 ms: spell unit=lightning "
            "pos=(500, 400) count=3 note=AD center"
        ) in caplog.text
