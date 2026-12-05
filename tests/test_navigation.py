"""Offline navigation checks: real fixture frames, scripted detector, fake time."""

from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest

from executor.navigation import NavResult, navigate_to_scouting, tap_return_home
from vision.screen_state import ScreenObservation


BUTTONS = {
    "result": (905, 900),
    "home": (120, 920),
    "attack_menu": (700, 700),
    "army_confirm": (1957, 976),
}


@pytest.fixture(scope="module")
def frame():
    image = cv2.imread(str(Path(__file__).parent / "fixtures/bases/base_001.png"))
    assert image is not None
    return image


class Device:
    def __init__(self, frames):
        self.frames = frames
        self.screenshots = 0
        self.taps = []

    def screenshot(self):
        frame = self.frames[min(self.screenshots, len(self.frames) - 1)]
        self.screenshots += 1
        return frame

    def tap(self, x, y):
        self.taps.append((x, y))


class Detector:
    available = True

    def __init__(self, states):
        self.states = states
        self.calls = 0
        self.last = None

    def classify(self, frame):
        self.last = self.states[min(self.calls, len(self.states) - 1)]
        self.calls += 1
        state = "unknown" if self.last == "scouting" else self.last
        return ScreenObservation(state, 1.0, BUTTONS.get(state))


class Clock:
    def __init__(self):
        self.now = 0.0
        self.delays = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.delays.append(seconds)
        self.now += seconds


def navigate(device, detector, **kwargs):
    timer = Clock()
    return navigate_to_scouting(
        device, detector, is_scouting_fn=lambda _: detector.last == "scouting",
        clock=timer, sleep=timer.sleep, **kwargs,
    )


def test_full_route(frame):
    scouting = frame.copy()
    device = Device([frame] * 6 + [scouting])
    detector = Detector(["result", "home", "attack_menu", "army_confirm", "unknown", "unknown", "scouting"])
    timer = Clock()
    result, returned = navigate_to_scouting(
        device, detector, is_scouting_fn=lambda image: image is scouting,
        dry_run=False, clock=timer, sleep=timer.sleep,
    )
    assert result == NavResult("scouting", 4, 4, "scouting", "layar scouting terdeteksi")
    assert returned is scouting
    assert device.taps == list(BUTTONS.values())
    assert timer.delays == [1.5, 1.5, 1.5, 1.5, 1.0, 1.0, 1.0]
    assert device.screenshots == 8


@pytest.mark.parametrize("fresh_state", ["scouting", "unknown", "portrait"])
def test_settle_after_navigation_uses_fresh_scouting_or_continues_polling(frame, fresh_state):
    scouting = frame.copy()
    fresh = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE) if fresh_state == "portrait" else frame.copy()
    settled_later = frame.copy()
    frames = [frame, scouting, fresh] if fresh_state != "unknown" else [frame, scouting, fresh, settled_later, settled_later]
    device = Device(frames)
    timer = Clock()
    inspected = []

    def is_scouting(image):
        inspected.append(image)
        return (
            image is scouting
            or (image is fresh and fresh_state == "scouting")
            or image is settled_later
        )

    result, returned = navigate_to_scouting(
        device, Detector(["home", "unknown"]), is_scouting_fn=is_scouting,
        dry_run=False, clock=timer, sleep=timer.sleep,
    )
    assert device.taps == [BUTTONS["home"]]
    assert result.taps == 1
    if fresh_state == "portrait":
        assert timer.delays == [1.5, 1.0]
        assert device.screenshots == 3
        assert result.status == "portrait"
        assert returned is None
        assert len(inspected) == 1
    elif fresh_state == "scouting":
        assert timer.delays == [1.5, 1.0]
        assert device.screenshots == 3
        assert result.status == "scouting"
        assert returned is fresh
        assert len(inspected) == 2
    else:
        # fresh failed is_scouting_fn: must NOT return pre-settle scouting frame; polls again and settles cleanly.
        assert timer.delays == [1.5, 1.0, 1.0, 1.0]
        assert device.screenshots == 5
        assert result.status == "scouting"
        assert returned is settled_later
        assert returned is not scouting


@pytest.mark.parametrize("dry_run", [False, True])
def test_already_scouting_has_no_settle(frame, dry_run):
    device = Device([frame])
    timer = Clock()
    result, returned = navigate_to_scouting(
        device, Detector(["scouting"]), is_scouting_fn=lambda _: True,
        dry_run=dry_run, clock=timer, sleep=timer.sleep,
    )
    assert result.status == "scouting"
    assert returned is frame
    assert device.screenshots == 1
    assert device.taps == timer.delays == []


def test_settle_can_be_disabled(frame):
    device = Device([frame])
    timer = Clock()
    detector = Detector(["home", "scouting"])
    result, returned = navigate_to_scouting(
        device, detector, is_scouting_fn=lambda _: detector.last == "scouting",
        dry_run=False, settle_s=0, clock=timer, sleep=timer.sleep,
    )
    assert result.status == "scouting"
    assert returned is frame
    assert timer.delays == [1.5]
    assert device.screenshots == 2


@pytest.mark.parametrize("state", BUTTONS)
def test_dry_run_never_taps(frame, state, caplog):
    device = Device([frame])
    with caplog.at_level("INFO", logger="executor.navigation"):
        result, returned = navigate(device, Detector([state]))
    assert result == NavResult("dry_run_nav", 1, 0, state, f"dry-run: tap {state} dilewati")
    assert returned is frame
    assert device.taps == []
    assert "akan tap" in caplog.text


def test_permanent_unknown(frame):
    device = Device([frame])
    result, returned = navigate(device, Detector(["unknown"]), dry_run=False, max_unknown_polls=4)
    assert result.status == "timeout"
    assert result.last_state == "unknown"
    assert (result.steps, result.taps) == (0, 0)
    assert device.screenshots == 4
    assert device.taps == []
    assert returned is frame


def test_repeated_home_stops_at_tap_budget(frame):
    device = Device([frame])
    result, returned = navigate(device, Detector(["home"]), dry_run=False, max_steps=3)
    assert result.status == "timeout"
    assert (result.steps, result.taps) == (3, 3)
    assert device.taps == [BUTTONS["home"]] * 3
    assert returned is frame


def test_unknown_budget_resets_after_button(frame):
    device = Device([frame])
    result, _ = navigate(device, Detector(["unknown", "home", "unknown", "scouting"]),
                         dry_run=False, max_unknown_polls=2)
    assert result.status == "scouting"
    assert device.taps == [BUTTONS["home"]]


@pytest.mark.parametrize("middle", [False, True])
@pytest.mark.parametrize("helper", ["navigate", "return_home"])
def test_portrait_stops_before_classifying_or_tapping_portrait(frame, middle, helper):
    portrait = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    device = Device([frame, portrait] if middle else [portrait])
    detector = Detector(["result"])
    timer = Clock()
    if helper == "navigate":
        result, returned = navigate(device, detector, dry_run=False)
        assert returned is None
    else:
        result = tap_return_home(device, detector, dry_run=False, clock=timer, sleep=timer.sleep)
    assert result.status == "portrait"
    assert result.taps == int(middle)
    assert device.taps == ([BUTTONS["result"]] if middle else [])
    assert detector.calls == int(middle)


@pytest.mark.parametrize("helper", [navigate_to_scouting, tap_return_home])
def test_unavailable_detector_never_reads_device(helper):
    kwargs = {"is_scouting_fn": lambda _: pytest.fail("must not inspect scouting")} if helper is navigate_to_scouting else {}
    result = helper(object(), SimpleNamespace(available=False), **kwargs)
    if isinstance(result, tuple):
        result, returned = result
        assert returned is None
    assert result == NavResult("detector_unavailable", 0, 0, "unknown", "detector tidak tersedia")


@pytest.mark.parametrize(
    "states,dry_run,status,taps,screenshots",
    [(["result", "unknown", "home"], False, "home", 1, 3),
     (["home"], False, "home", 0, 1),
     (["result", "unknown"], False, "timeout", 1, 4),
     (["result"], True, "dry_run_nav", 0, 1),
     (["attack_menu"], False, "timeout", 0, 1),
     (["army_confirm"], False, "timeout", 0, 1),
     (["unknown"], False, "timeout", 0, 4)],
)
def test_return_home(frame, states, dry_run, status, taps, screenshots, caplog):
    device = Device([frame])
    timer = Clock()
    with caplog.at_level("INFO", logger="executor.navigation"):
        result = tap_return_home(device, Detector(states), dry_run=dry_run,
                                 timeout_s=3, poll_s=1, clock=timer, sleep=timer.sleep)
    assert result.status == status
    assert result.taps == taps
    assert device.taps == [BUTTONS["result"]] * taps
    assert device.screenshots == screenshots
    assert timer.now <= 3
    if dry_run:
        assert "akan tap Ke Beranda" in caplog.text


def test_return_home_stalled_clock_is_bounded(frame):
    device = Device([frame])
    result = tap_return_home(device, Detector(["result", "unknown"]), dry_run=False,
                             timeout_s=3, poll_s=1, clock=lambda: 0, sleep=lambda _: None)
    assert result.status == "timeout"
    assert device.screenshots == 4


def test_known_state_without_action_never_taps(frame):
    device = Device([frame])
    detector = SimpleNamespace(classify=lambda _: SimpleNamespace(state="home", action_pos=None))
    result, _ = navigate(device, detector, dry_run=False, max_unknown_polls=2)
    assert result.status == "timeout"
    assert device.taps == []
    assert device.screenshots == 2


def test_nav_result_is_frozen():
    result = NavResult("home", 0, 0, "home", "sudah di home")
    with pytest.raises(FrozenInstanceError):
        result.status = "timeout"


def test_settle_runs_after_unknown_polls_without_taps(frame):
    clouds = frame.copy()
    fog_opening = frame.copy()
    settled = frame.copy()
    device = Device([clouds, fog_opening, settled])
    timer = Clock()
    result, returned = navigate_to_scouting(
        device,
        Detector(["unknown", "unknown"]),
        is_scouting_fn=lambda img: img is fog_opening or img is settled,
        dry_run=False,
        clock=timer,
        sleep=timer.sleep,
    )
    assert result == NavResult("scouting", 0, 0, "scouting", "layar scouting terdeteksi")
    assert device.taps == []
    assert timer.delays == [1.0, 1.0]
    assert device.screenshots == 3
    assert returned is settled


def test_settle_fog_false_positive_times_out_with_last_frame(frame):
    fog_frame = frame.copy()
    post_settle = frame.copy()
    device = Device([frame, fog_frame, post_settle])
    timer = Clock()
    result, returned = navigate_to_scouting(
        device,
        Detector(["home", "unknown", "unknown"]),
        is_scouting_fn=lambda img: img is fog_frame,
        dry_run=False,
        max_unknown_polls=2,
        clock=timer,
        sleep=timer.sleep,
    )
    assert result.status == "timeout"
    assert returned is post_settle
    assert returned is not fog_frame


def test_return_home_retries_initial_unknown_frames_before_tapping_result(frame):
    device = Device([frame])
    timer = Clock()
    result = tap_return_home(
        device,
        Detector(["unknown", "unknown", "result", "home"]),
        dry_run=False,
        timeout_s=5,
        poll_s=1,
        clock=timer,
        sleep=timer.sleep,
    )
    assert result == NavResult("home", 1, 1, "home", "layar home terdeteksi")
    assert device.taps == [BUTTONS["result"]]
    assert device.screenshots == 4
    assert timer.delays == [1.0, 1.0, 1.0]
