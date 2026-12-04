import pytest

from core.fakes import FakeDevice
from executor.state_machine import BattleStateMachine, BotState, wait_for_result


class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class SequenceDetector:
    def __init__(self, values):
        self.values = iter(values)
        self.calls = 0

    def is_result_screen(self, img):
        self.calls += 1
        return next(self.values, False)


LEGAL = {
    (BotState.SCOUTING, BotState.SCOUTING),
    (BotState.SCOUTING, BotState.ATTACKING),
    (BotState.ATTACKING, BotState.RESULT),
    (BotState.ATTACKING, BotState.HOME),
    (BotState.RESULT, BotState.HOME),
    (BotState.HOME, BotState.SCOUTING),
}


def machine_at(state):
    machine = BattleStateMachine()
    if state != BotState.SCOUTING:
        machine.transition(BotState.ATTACKING)
    if state in (BotState.RESULT, BotState.HOME):
        machine.transition(BotState.RESULT)
    if state == BotState.HOME:
        machine.transition(BotState.HOME)
    return machine


@pytest.mark.parametrize("source", list(BotState))
@pytest.mark.parametrize("target", list(BotState))
def test_transition_matrix(source, target):
    machine = machine_at(source)
    old_history = machine.history
    if (source, target) in LEGAL:
        event = machine.transition(target, "test event")
        assert machine.state == target
        assert event.previous == source
        assert event.current == target
        assert event.reason == "test event"
        assert machine.history == old_history + (event,)
    else:
        with pytest.raises(ValueError, match="Illegal battle transition"):
            machine.transition(target)
        assert machine.state == source
        assert machine.history == old_history


def test_timestamp_history_and_dry_run_log(caplog):
    clock = FakeClock()
    machine = BattleStateMachine(clock=clock)
    assert machine.dry_run is True
    assert machine.history == ()
    machine.transition(BotState.ATTACKING, "plan executed")
    clock.sleep(1)
    # End of the action timeline is not evidence of battle completion.
    assert machine.state == BotState.ATTACKING
    machine.transition(BotState.RESULT, "result icon detected")
    with caplog.at_level("INFO"):
        machine.transition(BotState.HOME, "return home simulated")
    machine.transition(BotState.SCOUTING)
    assert [e.timestamp for e in machine.history] == [100, 101, 101, 101]
    assert "dry_run=True" in caplog.text


def test_invalid_state_does_not_mutate_history():
    machine = BattleStateMachine()
    with pytest.raises(ValueError):
        machine.transition("ATTACKING")
    assert machine.state == BotState.SCOUTING
    assert machine.history == ()


def test_wait_for_result_detected_without_real_sleep():
    clock = FakeClock()
    detector = SequenceDetector([False, False, True])
    device = FakeDevice()
    assert wait_for_result(device, detector, 10, 2, clock=clock, sleep=clock.sleep)
    assert detector.calls == 3
    assert clock.sleeps == [2, 2]
    assert device.taps == []


def test_wait_timeout_caps_last_sleep():
    clock = FakeClock()
    detector = SequenceDetector([])
    assert not wait_for_result(FakeDevice(), detector, 5, 2, clock=clock, sleep=clock.sleep)
    assert clock.sleeps == [2, 2, 1]
    assert detector.calls == 4


@pytest.mark.parametrize("found", [True, False])
def test_zero_timeout_checks_once(found):
    clock = FakeClock()
    detector = SequenceDetector([found])
    assert wait_for_result(FakeDevice(), detector, 0, 1, clock=clock, sleep=clock.sleep) is found
    assert detector.calls == 1
    assert clock.sleeps == []


@pytest.mark.parametrize("timeout,poll", [(-1, 1), (1, 0), (1, -1),
                                         (float("inf"), 1), (1, float("nan"))])
def test_invalid_poll_arguments(timeout, poll):
    with pytest.raises(ValueError):
        wait_for_result(FakeDevice(), SequenceDetector([]), timeout, poll)


def test_detector_error_propagates():
    class BrokenDetector:
        def is_result_screen(self, img):
            raise RuntimeError("detector failed")

    with pytest.raises(RuntimeError, match="detector failed"):
        wait_for_result(FakeDevice(), BrokenDetector(), 1, 1)
