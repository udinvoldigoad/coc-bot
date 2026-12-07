"""Unit test Builder Base 2.0: state machine 2-stage, BBExecutor & navigasi aman."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import logging
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from builder_base.executor import BBExecutor, _is_safe_battlefield_point as bb_safe_point
from executor.executor import Executor, _is_safe_battlefield_point as home_safe_point
from builder_base.navigation import (
    BBNavResult,
    bb_navigate_to_scouting,
    bb_tap_return_home,
)
from builder_base.state_machine import (
    BBBattleStateMachine,
    BBBotState,
    BBStateEvent,
    VALID_TRANSITIONS,
    wait_stage_outcome,
)
from builder_base.strategy import bb_rule_based_plan
from core.contracts import (
    Action,
    ArmySlot,
    BaseAnalysis,
    BattlePlan,
    BBox,
    Corner,
    Detection,
    ScreenProfile,
    Side,
    SpawnPoint,
)
from core.fakes import FakeDevice

FIXTURE_BASE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "bases" / "base_001.png"

BB_BUTTONS = {
    "bb_result": (905, 900),
    "bb_home": (120, 920),
    "bb_attack_menu": (1200, 740),
}


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class ScriptedDevice:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = frames
        self.screenshots = 0
        self.taps: list[tuple[int, int]] = []

    def screenshot(self) -> np.ndarray:
        frame = self.frames[min(self.screenshots, len(self.frames) - 1)]
        self.screenshots += 1
        return frame

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        pass

    def screen_size(self) -> tuple[int, int]:
        h, w = self.frames[0].shape[:2]
        return (w, h)

    def zoom_out(self) -> None:
        pass

    def pan(self, dx: int, dy: int) -> None:
        pass


class ScriptedBBDetector:
    def __init__(
        self,
        states: list[str],
        *,
        available: bool = True,
        result_available: bool | None = None,
        with_is_result: bool = True,
    ) -> None:
        self.states = states
        self.available = available
        if result_available is not None:
            self.result_available = result_available
        self.calls = 0
        self.last: str | None = None
        if not with_is_result:
            # Hilangkan atribut method pada instance untuk test fallback ke classify().
            self.is_result_screen = None  # type: ignore[assignment]

    def _next_state(self) -> str:
        state = self.states[min(self.calls, len(self.states) - 1)]
        self.last = state
        self.calls += 1
        return state

    def classify(self, frame: np.ndarray) -> SimpleNamespace:
        raw = self._next_state()
        state = "unknown" if raw in ("scouting", "stage_2") else raw
        return SimpleNamespace(state=state, confidence=1.0, action_pos=BB_BUTTONS.get(state))

    def is_result_screen(self, frame: np.ndarray) -> bool:
        return self._next_state() == "bb_result"


@pytest.fixture(scope="module")
def landscape_frame() -> np.ndarray:
    img = cv2.imread(str(FIXTURE_BASE))
    assert img is not None, f"Fixture hilang: {FIXTURE_BASE}"
    assert img.shape[1] > img.shape[0]
    return img


@pytest.fixture(scope="module")
def portrait_frame(landscape_frame: np.ndarray) -> np.ndarray:
    rotated = cv2.rotate(landscape_frame, cv2.ROTATE_90_CLOCKWISE)
    assert rotated.shape[0] > rotated.shape[1]
    return rotated


def _sample_bb_army() -> list[ArmySlot]:
    return [
        ArmySlot("boxer_giant", "troop", 2, (200, 1000), ready=True),
        ArmySlot("bomber", "troop", 2, (350, 1000), ready=True),
        ArmySlot("battle_machine", "hero", 1, (500, 1000), ready=True),
        ArmySlot("raged_barbarian", "troop", 4, (650, 1000), ready=True),
        ArmySlot("battle_copter", "hero", 1, (800, 1000), ready=False),
    ]


# =====================================================================
# 1. BBBattleStateMachine
# =====================================================================


def test_state_machine_1_stage_flow(caplog):
    clock = FakeClock(start=10.0)
    sm = BBBattleStateMachine(clock=clock)
    assert sm.state == BBBotState.BB_HOME
    assert sm.dry_run is True
    assert sm.stage_reached == 1
    assert sm.history == []

    with caplog.at_level(logging.INFO, logger="builder_base.state_machine"):
        sm.transition(BBBotState.BB_MATCHING, "find now tapped")
        clock.sleep(2.0)
        sm.transition(BBBotState.STAGE_1_SCOUTING, "opponent found")
        clock.sleep(1.0)
        sm.transition(BBBotState.STAGE_1_ATTACKING, "stage 1 plan started")
        clock.sleep(45.0)
        sm.transition(BBBotState.BB_RESULT, "stage 1 ended < 100%")
        clock.sleep(1.5)
        sm.transition(BBBotState.BB_HOME, "returned home")

    assert sm.state == BBBotState.BB_HOME
    assert sm.stage_reached == 1
    assert len(sm.history) == 5
    assert [e.current for e in sm.history] == [
        BBBotState.BB_MATCHING,
        BBBotState.STAGE_1_SCOUTING,
        BBBotState.STAGE_1_ATTACKING,
        BBBotState.BB_RESULT,
        BBBotState.BB_HOME,
    ]
    assert [e.timestamp for e in sm.history] == [10.0, 12.0, 13.0, 58.0, 59.5]
    assert "dry_run=True" in caplog.text


def test_state_machine_2_stage_full_flow_and_reset_on_next_battle():
    clock = FakeClock(start=100.0)
    sm = BBBattleStateMachine(dry_run=False, clock=clock)

    route = [
        BBBotState.BB_MATCHING,
        BBBotState.STAGE_1_SCOUTING,
        BBBotState.STAGE_1_ATTACKING,
        BBBotState.STAGE_2_TRANSITION,
        BBBotState.STAGE_2_SCOUTING,
        BBBotState.STAGE_2_ATTACKING,
        BBBotState.BB_RESULT,
        BBBotState.BB_HOME,
    ]
    for idx, target in enumerate(route):
        event = sm.transition(target, f"step {idx}")
        assert isinstance(event, BBStateEvent)
        assert event.current == target.value
        clock.sleep(1.0)

    assert sm.state == BBBotState.BB_HOME
    # stage_reached tetap 2 setelah battle selesai agar bisa dicatat telemetry.
    assert sm.stage_reached == 2
    assert len(sm.history) == len(route)

    # Memulai battle baru dari BB_HOME mereset stage_reached kembali ke 1.
    sm.transition(BBBotState.BB_MATCHING, "next battle")
    assert sm.stage_reached == 1


@pytest.mark.parametrize(
    "path_to_state",
    [
        [BBBotState.BB_MATCHING],
        [BBBotState.STAGE_1_SCOUTING],
        [BBBotState.STAGE_1_SCOUTING, BBBotState.STAGE_1_ATTACKING],
        [
            BBBotState.STAGE_1_SCOUTING,
            BBBotState.STAGE_1_ATTACKING,
            BBBotState.STAGE_2_TRANSITION,
        ],
        [
            BBBotState.STAGE_1_SCOUTING,
            BBBotState.STAGE_1_ATTACKING,
            BBBotState.STAGE_2_TRANSITION,
            BBBotState.STAGE_2_SCOUTING,
        ],
        [
            BBBotState.STAGE_1_SCOUTING,
            BBBotState.STAGE_1_ATTACKING,
            BBBotState.STAGE_2_TRANSITION,
            BBBotState.STAGE_2_SCOUTING,
            BBBotState.STAGE_2_ATTACKING,
        ],
        [
            BBBotState.STAGE_1_SCOUTING,
            BBBotState.STAGE_1_ATTACKING,
            BBBotState.BB_RESULT,
        ],
    ],
)
def test_state_machine_safe_abort_to_bb_home(path_to_state):
    sm = BBBattleStateMachine()
    for st in path_to_state:
        sm.transition(st)
    event = sm.abort("dry-run/portrait abort")
    assert event is not None
    assert event.previous == path_to_state[-1]
    assert event.current == BBBotState.BB_HOME
    assert sm.state == BBBotState.BB_HOME
    assert sm.abort("already home") is None


@pytest.mark.parametrize("source", list(BBBotState))
@pytest.mark.parametrize("target", list(BBBotState))
def test_state_machine_transition_matrix(source, target):
    sm = BBBattleStateMachine(initial_state=source)
    old_history = sm.history
    old_stage = sm.stage_reached
    if target in VALID_TRANSITIONS[source]:
        assert sm.can_transition(target) is True
        event = sm.transition(target, "valid")
        assert sm.state == target
        assert event.previous == source
        assert event.current == target
        assert sm.history == old_history + [event]
    else:
        assert sm.can_transition(target) is False
        with pytest.raises(ValueError, match="Illegal Builder Base transition"):
            sm.transition(target)
        assert sm.state == source
        assert sm.history == old_history
        assert sm.stage_reached == old_stage


def test_state_machine_rejects_raw_string_and_frozen_event():
    sm = BBBattleStateMachine()
    with pytest.raises(ValueError):
        sm.transition("BB_MATCHING")  # type: ignore[arg-type]
    assert sm.state == BBBotState.BB_HOME
    assert sm.history == []

    event = sm.transition(BBBotState.BB_MATCHING, "ok")
    with pytest.raises(FrozenInstanceError):
        event.reason = "mutated"  # type: ignore[misc]


# =====================================================================
# 2. wait_stage_outcome
# =====================================================================


def test_wait_stage_outcome_detects_result_via_is_result_screen(landscape_frame):
    result_frame = landscape_frame.copy()
    device = ScriptedDevice([landscape_frame, landscape_frame, result_frame])
    detector = ScriptedBBDetector(
        ["unknown", "unknown", "bb_result"],
        available=False,
        result_available=True,
    )
    clock = FakeClock()

    outcome, returned = wait_stage_outcome(
        device,
        detector,
        is_stage2_scouting_fn=lambda _: False,
        timeout_s=10.0,
        poll_s=2.0,
        clock=clock,
        sleep=clock.sleep,
    )

    assert outcome == "result"
    assert returned is result_frame
    assert clock.sleeps == [2.0, 2.0]
    assert device.taps == []


def test_wait_stage_outcome_detects_result_via_classify_fallback(landscape_frame):
    result_frame = landscape_frame.copy()
    device = ScriptedDevice([landscape_frame, result_frame])
    detector = ScriptedBBDetector(
        ["unknown", "bb_result"],
        with_is_result=False,
    )
    clock = FakeClock()

    outcome, returned = wait_stage_outcome(
        device,
        detector,
        timeout_s=10.0,
        poll_s=1.0,
        clock=clock,
        sleep=clock.sleep,
    )

    assert outcome == "result"
    assert returned is result_frame
    assert clock.sleeps == [1.0]
    assert device.taps == []


def test_wait_stage_outcome_detects_stage_2_transition(landscape_frame):
    stage2_frame = landscape_frame.copy()
    device = ScriptedDevice([landscape_frame, landscape_frame, stage2_frame])
    detector = ScriptedBBDetector(["unknown", "unknown", "unknown"])
    clock = FakeClock()

    outcome, returned = wait_stage_outcome(
        device,
        detector,
        is_stage2_scouting_fn=lambda img: img is stage2_frame,
        timeout_s=30.0,
        poll_s=1.5,
        clock=clock,
        sleep=clock.sleep,
    )

    assert outcome == "stage_2"
    assert returned is stage2_frame
    assert clock.sleeps == [1.5, 1.5]
    assert device.taps == []


def test_wait_stage_outcome_portrait_stops_immediately(landscape_frame, portrait_frame):
    device = ScriptedDevice([landscape_frame, portrait_frame])
    detector = ScriptedBBDetector(["unknown"])
    stage2_calls = 0

    def check_stage2(_img):
        nonlocal stage2_calls
        stage2_calls += 1
        return False

    clock = FakeClock()
    outcome, returned = wait_stage_outcome(
        device,
        detector,
        is_stage2_scouting_fn=check_stage2,
        timeout_s=10.0,
        poll_s=1.0,
        clock=clock,
        sleep=clock.sleep,
    )

    assert outcome == "portrait"
    assert returned is None
    assert detector.calls == 1
    assert stage2_calls == 1
    assert device.taps == []


def test_wait_stage_outcome_timeout_and_stalled_clock_bounded(landscape_frame):
    # Advancing clock caps final sleep.
    clock = FakeClock()
    device = ScriptedDevice([landscape_frame])
    detector = ScriptedBBDetector(["unknown"])
    outcome, returned = wait_stage_outcome(
        device,
        detector,
        timeout_s=5.0,
        poll_s=2.0,
        clock=clock,
        sleep=clock.sleep,
    )
    assert (outcome, returned) == ("timeout", None)
    assert clock.sleeps == [2.0, 2.0, 1.0]
    assert device.screenshots == 4

    # Stalled clock (never advances) must still terminate within ceil(timeout_s / poll_s).
    sleeps: list[float] = []
    device2 = ScriptedDevice([landscape_frame])
    outcome2, returned2 = wait_stage_outcome(
        device2,
        ScriptedBBDetector(["unknown"]),
        timeout_s=3.0,
        poll_s=1.0,
        clock=lambda: 0.0,
        sleep=sleeps.append,
    )
    assert (outcome2, returned2) == ("timeout", None)
    assert len(sleeps) == 3
    assert device2.screenshots == 4

    # Zero timeout checks once with 0 sleeps.
    device3 = ScriptedDevice([landscape_frame])
    sleeps3: list[float] = []
    outcome3, _ = wait_stage_outcome(
        device3,
        ScriptedBBDetector(["unknown"]),
        timeout_s=0.0,
        poll_s=1.0,
        clock=lambda: 0.0,
        sleep=sleeps3.append,
    )
    assert outcome3 == "timeout"
    assert device3.screenshots == 1
    assert sleeps3 == []


@pytest.mark.parametrize(
    "timeout_s,poll_s",
    [(-1.0, 1.0), (1.0, 0.0), (1.0, -0.5), (float("inf"), 1.0), (1.0, float("nan"))],
)
def test_wait_stage_outcome_invalid_args(landscape_frame, timeout_s, poll_s):
    with pytest.raises(ValueError):
        wait_stage_outcome(
            ScriptedDevice([landscape_frame]),
            ScriptedBBDetector(["unknown"]),
            timeout_s=timeout_s,
            poll_s=poll_s,
        )


# =====================================================================
# 3. BBExecutor
# =====================================================================


@pytest.mark.parametrize("stage", [1, 2])
def test_bb_executor_dry_run_default_writes_stage_overlay_without_tapping(
    tmp_path, landscape_frame, stage
):
    army = _sample_bb_army()
    plan = BattlePlan([
        Action(0, "deploy", "boxer_giant", (750, 380), count=2, note="tank"),
        Action(400, "deploy", "battle_machine", (800, 350), count=1, note="hero"),
        Action(2500, "hero_ability", "boxer_giant", note="ability Boxer Giant Block"),
        Action(4400, "hero_ability", "battle_machine", note="hero ability 1/3"),
        Action(5000, "end"),
        Action(6000, "deploy", "bomber", (1200, 500), count=1, note="after end"),
    ])
    original = landscape_frame.copy()
    device = FakeDevice(frames=[landscape_frame])

    # Default dry_run=True (tidak perlu di-pass eksplisit).
    executed = BBExecutor(tmp_path).execute(
        plan, army, device, stage=stage, frame=landscape_frame
    )

    assert executed == 0
    assert device.taps == []
    # frame sudah diberikan -> 0 extra device.screenshot()!
    assert device.calls == []
    assert np.array_equal(landscape_frame, original)

    overlay_path = tmp_path / f"bb_stage{stage}_overlay.png"
    assert overlay_path.is_file()
    overlay = cv2.imread(str(overlay_path))
    assert overlay is not None
    assert not np.array_equal(overlay, original)


def test_bb_overlay_labels_deploys_and_positions_summary_clear_of_army_cards(tmp_path):
    frame = np.zeros((500, 1000, 3), dtype=np.uint8)
    army = [ArmySlot("boxer_giant", "troop", 1, (100, 450))]
    plan = BattlePlan([Action(0, "deploy", "boxer_giant", (500, 200))])

    BBExecutor(tmp_path).execute(
        plan,
        army,
        FakeDevice(screen_size=(1000, 500)),
        frame=frame,
    )

    overlay = cv2.imread(str(tmp_path / "bb_stage1_overlay.png"))
    assert overlay is not None
    assert np.any(np.all(overlay[170:188, 512:550] == 255, axis=2))
    assert np.any(overlay[95:115, 830:1000] != 0)


def test_bb_executor_live_deploy_troop_ability_and_3x_rechargeable_hero_ability(
    tmp_path, landscape_frame, caplog
):
    army = _sample_bb_army()
    plan = BattlePlan([
        Action(0, "deploy", "boxer_giant", (750, 380), count=2, note="tank TL"),
        Action(400, "deploy", "battle_machine", (800, 350), count=1, note="hero TL"),
        Action(2900, "hero_ability", "boxer_giant", note="ability Boxer Giant Block"),
        Action(4400, "hero_ability", "battle_machine", note="hero ability 1/3"),
        Action(19400, "hero_ability", "battle_machine", note="hero ability 2/3"),
        Action(34400, "hero_ability", "battle_machine", note="hero ability 3/3"),
        Action(34400, "end"),
    ])
    clock = FakeClock()
    device = FakeDevice(frames=[landscape_frame])
    overlay_path = tmp_path / "bb_stage1_overlay.png"
    taps_seen: list[tuple[int, int]] = []

    orig_tap = device.tap

    def checked_tap(x: int, y: int) -> None:
        assert overlay_path.is_file(), "overlay harus sudah ditulis sebelum tap pertama"
        taps_seen.append((x, y))
        orig_tap(x, y)

    device.tap = checked_tap  # type: ignore[method-assign]

    with caplog.at_level(logging.INFO, logger="builder_base.executor"):
        executed = BBExecutor(tmp_path).execute(
            plan,
            army,
            device,
            dry_run=False,
            stage=1,
            frame=landscape_frame,
            should_stop_fn=lambda: False,
            clock=clock,
            sleep=clock.sleep,
        )

    assert executed == 6
    assert taps_seen == [
        # deploy boxer_giant count=2
        (200, 1000), (750, 380), (750, 380),
        # deploy battle_machine count=1
        (500, 1000), (800, 350),
        # active ability troop boxer_giant (re-tap slot)
        (200, 1000),
        # 3x rechargeable hero ability battle_machine (re-tap slot 3x)
        (500, 1000),
        (500, 1000),
        (500, 1000),
    ]
    # Tidak ada sleep tunggal melebihi 1.0s saat should_stop_fn aktif!
    assert all(s <= 1.0 + 1e-9 for s in clock.sleeps)
    assert clock.now == pytest.approx(34.4)
    # 0 extra screenshot karena frame diberikan.
    assert all(c.name != "screenshot" for c in device.calls)
    # Cek audit log lengkap.
    assert "BB stage=1 executed action at t=0 ms: type=deploy unit=boxer_giant pos=(750, 380) count=2 note=tank TL" in caplog.text
    assert "BB stage=1 executed action at t=2900 ms: type=hero_ability unit=boxer_giant pos=None count=1 note=ability Boxer Giant Block" in caplog.text
    assert "BB stage=1 executed action at t=34400 ms: type=hero_ability unit=battle_machine pos=None count=1 note=hero ability 3/3" in caplog.text


def test_bb_executor_preserves_deploy_and_ability_gaps_under_tap_latency(monkeypatch):
    monkeypatch.setattr("builder_base.executor.SLOT_SELECT_DELAY_MS", 0)
    monkeypatch.setattr("builder_base.executor.REPEAT_TAP_DELAY_MS", 0)
    now = 0.0
    ability_tap_starts: list[float] = []
    slot_pos = (10, 1000)
    deploy_pos = (500, 500)

    def clock() -> float:
        return now

    def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    device = FakeDevice(screen_size=(2400, 1080))

    def slow_tap(x: int, y: int) -> None:
        nonlocal now
        if (x, y) == slot_pos:
            ability_tap_starts.append(now)
            now += 0.2
        elif (x, y) == deploy_pos:
            now += 1.5

    device.tap = slow_tap  # type: ignore[method-assign]
    army = [ArmySlot("cannon_cart", "troop", 1, slot_pos)]
    plan = BattlePlan([
        Action(0, "deploy", "cannon_cart", deploy_pos),
        Action(9000, "hero_ability", "cannon_cart"),
        Action(15000, "hero_ability", "cannon_cart"),
    ])

    BBExecutor().execute(
        plan,
        army,
        device,
        dry_run=False,
        clock=clock,
        sleep=advance,
    )

    assert len(ability_tap_starts) == 3  # deploy slot plus two ability taps
    first_ability_end = ability_tap_starts[1] + 0.2
    assert ability_tap_starts[1] - ability_tap_starts[0] >= 10.5
    assert ability_tap_starts[2] - first_ability_end >= 6.0


@pytest.mark.parametrize(
    ("safe_point", "pos", "expected"),
    [
        (bb_safe_point, (-1, 100), False),
        (bb_safe_point, (2400, 100), False),
        (bb_safe_point, (400, 950), False),
        (bb_safe_point, (850, 850), True),
        (home_safe_point, (400, 950), False),
        (home_safe_point, (850, 850), True),
    ],
)
def test_safe_battlefield_point_checks_bounds_and_army_cards(safe_point, pos, expected):
    army = [ArmySlot("unit", "troop", 1, (400, 1000))]
    assert safe_point(pos, (2400, 1080), army) is expected
    assert safe_point((15, 85), (100, 100), [ArmySlot("synthetic", "troop", 1, (10, 20))])


@pytest.mark.parametrize("executor_type", [BBExecutor, Executor])
def test_executors_skip_unsafe_live_deploy_targets(executor_type, caplog):
    army = [ArmySlot("unit", "troop", 2, (400, 1000))]
    device = FakeDevice(screen_size=(2400, 1080))
    plan = BattlePlan([
        Action(0, "deploy", "unit", (-1, 100)),
        Action(100, "deploy", "unit", (400, 950)),
        Action(200, "deploy", "unit", (850, 850)),
    ])

    with caplog.at_level(logging.WARNING):
        if executor_type is BBExecutor:
            BBExecutor().execute(plan, army, device, dry_run=False, sleep=lambda _: None)
        else:
            Executor().execute(plan, army, device, dry_run=False, sleep=lambda _: None)

    assert device.taps == [(400, 1000), (850, 850)]
    assert caplog.text.lower().count("skipping unsafe deploy target") == 2


def test_bb_executor_skips_unsafe_live_spell_target(caplog):
    army = [ArmySlot("spell", "spell", 1, (400, 1000))]
    device = FakeDevice(screen_size=(2400, 1080))
    plan = BattlePlan([Action(0, "spell", "spell", (400, 950))])

    with caplog.at_level(logging.WARNING):
        BBExecutor().execute(plan, army, device, dry_run=False)

    assert device.taps == []
    assert "skipping unsafe spell target" in caplog.text.lower()


def test_home_executor_skips_unsafe_live_spell_target(caplog):
    army = [ArmySlot("spell", "spell", 1, (400, 1000))]
    device = FakeDevice(screen_size=(2400, 1080))
    plan = BattlePlan([Action(0, "spell", "spell", (400, 950))])

    with caplog.at_level(logging.WARNING):
        Executor().execute(plan, army, device, dry_run=False)

    assert device.taps == []
    assert "skipping unsafe spell target" in caplog.text.lower()


def test_bb_executor_early_stop_during_15s_hero_recharge_wait(caplog):
    army = _sample_bb_army()
    plan = BattlePlan([
        Action(0, "deploy", "battle_machine", (800, 350), count=1, note="hero"),
        Action(4000, "hero_ability", "battle_machine", note="hero ability 1/3"),
        Action(19000, "hero_ability", "battle_machine", note="hero ability 2/3"),
        Action(34000, "hero_ability", "battle_machine", note="hero ability 3/3"),
        Action(34000, "end"),
    ])
    clock = FakeClock()
    device = FakeDevice()
    # Layar berubah ke Stage 2 / Result tepat di t=7.0s (di tengah jeda 15s recharge!).
    checks: list[float] = []

    def should_stop() -> bool:
        checks.append(clock.now)
        return clock.now >= 7.0

    with caplog.at_level(logging.INFO, logger="builder_base.executor"):
        executed = BBExecutor().execute(
            plan,
            army,
            device,
            dry_run=False,
            stage=1,
            should_stop_fn=should_stop,
            clock=clock,
            sleep=clock.sleep,
        )

    # Hanya deploy (t=0) dan hero ability #1 (t=4s) yang dieksekusi; ability #2 dan #3 TIDAK ditap!
    assert executed == 2
    assert device.taps == [(500, 1000), (800, 350), (500, 1000)]
    assert clock.now == pytest.approx(7.0)
    assert all(s <= 1.0 + 1e-9 for s in clock.sleeps)
    assert any(t >= 7.0 for t in checks)
    assert "early stop before t=19000 ms" in caplog.text


def test_bb_executor_early_stop_stalled_clock_is_bounded():
    army = _sample_bb_army()
    plan = BattlePlan([
        Action(0, "deploy", "battle_machine", (800, 350), count=1),
        Action(15000, "hero_ability", "battle_machine"),
        Action(15000, "end"),
    ])
    sleeps: list[float] = []
    polls = 0

    def should_stop() -> bool:
        nonlocal polls
        polls += 1
        return polls >= 4

    device = FakeDevice()
    executed = BBExecutor().execute(
        plan,
        army,
        device,
        dry_run=False,
        should_stop_fn=should_stop,
        clock=lambda: 0.0,
        sleep=sleeps.append,
    )

    assert executed == 1
    assert device.taps == [(500, 1000), (800, 350)]
    assert len(sleeps) == 4  # 0.08 settle + 3 x 1.0s poll chunks


def test_bb_executor_should_stop_exception_resilience_and_3x_stop(caplog):
    army = _sample_bb_army()
    plan = BattlePlan([
        Action(0, "deploy", "battle_machine", (800, 350), count=1),
        Action(4000, "hero_ability", "battle_machine"),
        Action(10000, "hero_ability", "battle_machine"),
        Action(10000, "end"),
    ])

    # 1) 2 glitch ADB lalu pulih -> counter reset, timeline selesai tanpa crash.
    outcomes = [
        RuntimeError("adb glitch 1"),
        RuntimeError("adb glitch 2"),
        False,
        RuntimeError("adb glitch 3"),
        False,
    ]
    idx = 0

    def flaky_stop() -> bool:
        nonlocal idx
        item = outcomes[idx] if idx < len(outcomes) else False
        idx += 1
        if isinstance(item, Exception):
            raise item
        return item

    clock1 = FakeClock()
    dev1 = FakeDevice()
    with caplog.at_level(logging.WARNING, logger="builder_base.executor"):
        executed1 = BBExecutor().execute(
            plan,
            army,
            dev1,
            dry_run=False,
            should_stop_fn=flaky_stop,
            clock=clock1,
            sleep=clock1.sleep,
        )
    assert executed1 == 3
    assert dev1.taps == [(500, 1000), (800, 350), (500, 1000), (500, 1000)]
    assert "should_stop_fn gagal (2/3)" in caplog.text

    # 2) 3 kegagalan beruntun -> early stop aman tanpa crash.
    caplog.clear()
    calls = 0

    def dead_adb() -> bool:
        nonlocal calls
        calls += 1
        raise RuntimeError(f"adb dead #{calls}")

    clock2 = FakeClock()
    dev2 = FakeDevice()
    with caplog.at_level(logging.WARNING, logger="builder_base.executor"):
        executed2 = BBExecutor().execute(
            plan,
            army,
            dev2,
            dry_run=False,
            should_stop_fn=dead_adb,
            clock=clock2,
            sleep=clock2.sleep,
        )
    assert executed2 == 1  # hanya deploy awal; hero_ability t=4000 dibatalkan
    assert calls == 3
    assert dev2.taps == [(500, 1000), (800, 350)]
    assert "3 kegagalan should_stop_fn beruntun" in caplog.text


def test_bb_executor_skips_redundant_should_stop_after_deadline():
    army = _sample_bb_army()
    plan = BattlePlan([
        Action(0, "wait"),
        Action(2500, "wait"),
        Action(2500, "end"),
    ])
    clock = FakeClock()
    check_times: list[float] = []

    def record_stop() -> bool:
        check_times.append(clock.now)
        return False

    executed = BBExecutor(early_stop_poll_s=1.0).execute(
        plan,
        army,
        FakeDevice(),
        dry_run=False,
        should_stop_fn=record_stop,
        clock=clock,
        sleep=clock.sleep,
    )
    assert executed == 2
    # Cek dilakukan di t=0.0, 1.0, 2.0; TIDAK cek ulang di t=2.5 (baru 0.5s < 1.0s).
    assert check_times == [pytest.approx(0.0), pytest.approx(1.0), pytest.approx(2.0)]

    # Simulasikan latency ADB 0.8s per cek: cek ke-2 selesai lewat deadline -> 0 cek tambahan.
    clock2 = FakeClock()
    check_times2: list[float] = []

    def slow_stop() -> bool:
        check_times2.append(clock2.now)
        clock2.now += 0.8
        return False

    plan2 = BattlePlan([Action(0, "wait"), Action(2000, "wait"), Action(2000, "end")])
    BBExecutor(early_stop_poll_s=1.0).execute(
        plan2,
        army,
        FakeDevice(),
        dry_run=False,
        should_stop_fn=slow_stop,
        clock=clock2,
        sleep=clock2.sleep,
    )
    assert len(check_times2) == 2


def test_bb_executor_dedupes_duplicate_army_slots_first_wins():
    dup_army = [
        ArmySlot("boxer_giant", "troop", 2, (200, 1000), ready=True),
        ArmySlot("boxer_giant", "troop", 2, (999, 1000), ready=True),
    ]
    plan = BattlePlan([
        Action(0, "deploy", "boxer_giant", (750, 380), count=1),
        Action(100, "end"),
    ])
    clock = FakeClock()
    device = FakeDevice()
    executed = BBExecutor().execute(
        plan, dup_army, device, dry_run=False, clock=clock, sleep=clock.sleep
    )
    assert executed == 1
    assert device.taps == [(200, 1000), (750, 380)]


def test_bb_executor_stops_at_end_and_ignores_actions_after_end():
    army = _sample_bb_army()
    plan = BattlePlan([
        Action(0, "deploy", "boxer_giant", (750, 380), count=1),
        Action(500, "wait", note="pause"),
        Action(2000, "end"),
        Action(3000, "deploy", "nonexistent_unit", (900, 400), count=1),
        Action(4000, "hero_ability", "battle_machine"),
    ])
    clock = FakeClock()
    device = FakeDevice()

    executed = BBExecutor().execute(
        plan,
        army,
        device,
        dry_run=False,
        clock=clock,
        sleep=clock.sleep,
    )

    assert executed == 2  # deploy + wait
    assert device.taps == [(200, 1000), (750, 380)]
    # Tidak menunggu timestamp end (2000ms) maupun aksi setelah end.
    assert clock.now == pytest.approx(0.5)


def test_bb_executor_validates_units_and_skips_not_ready_and_spell():
    army = _sample_bb_army()
    device = FakeDevice()

    # Unit tak dikenal sebelum end -> ValueError sebelum tap apa pun.
    bad_plan = BattlePlan([
        Action(0, "deploy", "boxer_giant", (750, 380), count=1),
        Action(200, "deploy", "ghost_troop", (760, 390), count=1),
        Action(500, "end"),
    ])
    with pytest.raises(ValueError, match="ghost_troop"):
        BBExecutor().execute(bad_plan, army, device, dry_run=False)
    assert device.taps == []

    # Invalid stage -> ValueError.
    with pytest.raises(ValueError, match="stage"):
        BBExecutor().execute(BattlePlan([Action(0, "end")]), army, device, stage=3)

    # Slot not ready dan spell dilewati tanpa tap.
    plan = BattlePlan([
        Action(0, "deploy", "battle_copter", (750, 380), count=1),  # ready=False
        Action(100, "spell", "rage", (1200, 540), count=1),  # unsupported in BB
        Action(200, "deploy", "boxer_giant", (750, 380), count=1),
        Action(300, "end"),
    ])
    clock = FakeClock()
    executed = BBExecutor().execute(
        plan, army, device, dry_run=False, clock=clock, sleep=clock.sleep
    )
    assert executed == 1
    assert device.taps == [(200, 1000), (750, 380)]


def test_bb_executor_runs_plan_from_bb_rule_based_plan(tmp_path, landscape_frame):
    profile = ScreenProfile((2400, 1080))
    army = [
        ArmySlot("boxer_giant", "troop", 2, profile.to_screen((200, 1000), Corner.BOTTOM_LEFT)),
        ArmySlot("bomber", "troop", 2, profile.to_screen((350, 1000), Corner.BOTTOM_LEFT)),
        ArmySlot("battle_machine", "hero", 1, profile.to_screen((500, 1000), Corner.BOTTOM_LEFT)),
    ]
    base = BaseAnalysis(
        screen_size=(2400, 1080),
        town_hall=Detection("BuilderHall", BBox(1150, 450, 100, 100), 0.95),
        zoom_ok=True,
        hidden_bottom=False,
        spawn_points=[
            SpawnPoint(0, (700, 420), Side.TOP_LEFT),
            SpawnPoint(1, (820, 340), Side.TOP_LEFT),
            SpawnPoint(2, (940, 260), Side.TOP_LEFT),
        ],
        core_center=(1200, 500),
    )
    plan = bb_rule_based_plan(base, army, stage=2)
    clock = FakeClock()
    device = FakeDevice(frames=[landscape_frame])

    executed = BBExecutor(tmp_path).execute(
        plan,
        army,
        device,
        dry_run=False,
        stage=2,
        frame=landscape_frame,
        should_stop_fn=lambda: False,
        clock=clock,
        sleep=clock.sleep,
    )

    from builder_base import config as bb_config

    assert executed == len(plan.actions) - 1  # semua aksi kecuali end
    assert (tmp_path / "bb_stage2_overlay.png").is_file()
    # Hero ability di-tap BB_HERO_MAX_ABILITY_USES_PER_STAGE kali + 1x deploy pada slot battle_machine.
    hero_slot = army[2].slot_pos
    assert device.taps.count(hero_slot) == 1 + bb_config.BB_HERO_MAX_ABILITY_USES_PER_STAGE


# =====================================================================
# 4. bb_navigate_to_scouting & bb_tap_return_home
# =====================================================================


@pytest.mark.parametrize(
    "detector",
    [
        None,
        SimpleNamespace(available=False),
        SimpleNamespace(available=False, result_available=False),
    ],
)
def test_bb_navigation_unavailable_detector_never_touches_device(detector):
    class GuardDevice:
        def screenshot(self):
            pytest.fail("device.screenshot() tidak boleh dipanggil")

        def tap(self, x, y):
            pytest.fail("device.tap() tidak boleh dipanggil")

    res_nav, frame = bb_navigate_to_scouting(
        GuardDevice(),  # type: ignore[arg-type]
        detector,
        is_scouting_fn=lambda _: pytest.fail("is_scouting_fn tidak boleh dipanggil"),
    )
    assert res_nav == BBNavResult(
        "detector_unavailable", 0, 0, "unknown", "detector BB tidak tersedia"
    )
    assert frame is None

    res_home = bb_tap_return_home(GuardDevice(), detector)  # type: ignore[arg-type]
    assert res_home == BBNavResult(
        "detector_unavailable", 0, 0, "unknown", "detector BB tidak tersedia"
    )


@pytest.mark.parametrize("state", list(BB_BUTTONS.keys()))
def test_bb_navigate_dry_run_never_taps(landscape_frame, state, caplog):
    device = ScriptedDevice([landscape_frame])
    detector = ScriptedBBDetector([state])
    clock = FakeClock()

    with caplog.at_level(logging.INFO, logger="builder_base.navigation"):
        result, returned = bb_navigate_to_scouting(
            device,
            detector,
            is_scouting_fn=lambda _: False,
            clock=clock,
            sleep=clock.sleep,
        )

    assert result == BBNavResult(
        "dry_run_nav", 1, 0, state, f"dry-run: tap {state} dilewati"
    )
    assert returned is landscape_frame
    assert device.taps == []
    assert "akan tap" in caplog.text


def test_bb_navigate_full_route_with_settle_frame(landscape_frame):
    scouting_initial = landscape_frame.copy()
    scouting_settled = landscape_frame.copy()
    device = ScriptedDevice(
        [landscape_frame] * 5 + [scouting_initial, scouting_settled]
    )
    detector = ScriptedBBDetector(
        ["bb_result", "bb_home", "bb_attack_menu", "unknown", "unknown", "scouting"]
    )
    clock = FakeClock()

    result, returned = bb_navigate_to_scouting(
        device,
        detector,
        is_scouting_fn=lambda img: img is scouting_initial,
        dry_run=False,
        settle_s=1.25,
        clock=clock,
        sleep=clock.sleep,
    )

    assert result == BBNavResult(
        "scouting", 3, 3, "scouting", "layar scouting BB terdeteksi"
    )
    # Frame yang dikembalikan WAJIB frame segar setelah jeda settle_s (kabut awan hilang).
    assert returned is scouting_settled
    assert device.taps == [
        BB_BUTTONS["bb_result"],
        BB_BUTTONS["bb_home"],
        BB_BUTTONS["bb_attack_menu"],
    ]
    assert clock.sleeps == [1.5, 1.5, 1.5, 1.0, 1.0, 1.25]


def test_bb_navigate_already_scouting_skips_settle(landscape_frame):
    device = ScriptedDevice([landscape_frame])
    detector = ScriptedBBDetector(["scouting"])
    clock = FakeClock()

    result, returned = bb_navigate_to_scouting(
        device,
        detector,
        is_scouting_fn=lambda _: True,
        dry_run=False,
        settle_s=1.0,
        clock=clock,
        sleep=clock.sleep,
    )

    assert result.status == "scouting"
    assert (result.steps, result.taps) == (0, 0)
    assert returned is landscape_frame
    assert device.screenshots == 1
    assert clock.sleeps == []


def test_bb_navigate_unknown_timeout_zero_blind_taps(landscape_frame):
    device = ScriptedDevice([landscape_frame])
    detector = ScriptedBBDetector(["unknown"])
    clock = FakeClock()

    result, returned = bb_navigate_to_scouting(
        device,
        detector,
        is_scouting_fn=lambda _: False,
        dry_run=False,
        max_unknown_polls=4,
        clock=clock,
        sleep=clock.sleep,
    )

    assert result.status == "timeout"
    assert result.last_state == "unknown"
    assert (result.steps, result.taps) == (0, 0)
    assert device.screenshots == 4
    assert device.taps == []
    assert returned is None


def test_bb_navigate_max_steps_and_null_action_pos(landscape_frame):
    # Max steps budget.
    device = ScriptedDevice([landscape_frame])
    clock = FakeClock()
    result, returned = bb_navigate_to_scouting(
        device,
        ScriptedBBDetector(["bb_home"]),
        is_scouting_fn=lambda _: False,
        dry_run=False,
        max_steps=2,
        clock=clock,
        sleep=clock.sleep,
    )
    assert result.status == "timeout"
    assert (result.steps, result.taps) == (2, 2)
    assert device.taps == [BB_BUTTONS["bb_home"]] * 2
    assert returned is None

    # Known state dengan action_pos=None -> 0 tap.
    device2 = ScriptedDevice([landscape_frame])
    null_pos_det = SimpleNamespace(
        available=True,
        classify=lambda _f: SimpleNamespace(state="bb_home", action_pos=None),
    )
    result2, _ = bb_navigate_to_scouting(
        device2,
        null_pos_det,
        is_scouting_fn=lambda _: False,
        dry_run=False,
        max_unknown_polls=2,
        clock=FakeClock(),
        sleep=lambda _: None,
    )
    assert result2.status == "timeout"
    assert device2.taps == []
    assert device2.screenshots == 2


@pytest.mark.parametrize("stage_case", ["start", "middle", "settle"])
def test_bb_navigate_portrait_stops_safely(landscape_frame, portrait_frame, stage_case):
    if stage_case == "start":
        device = ScriptedDevice([portrait_frame])
        detector = ScriptedBBDetector(["bb_home"])
        is_scouting = lambda _img: False
        expected_taps = 0
    elif stage_case == "middle":
        device = ScriptedDevice([landscape_frame, portrait_frame])
        detector = ScriptedBBDetector(["bb_home", "bb_attack_menu"])
        is_scouting = lambda _img: False
        expected_taps = 1
    else:
        scouting_frame = landscape_frame.copy()
        device = ScriptedDevice([landscape_frame, scouting_frame, portrait_frame])
        detector = ScriptedBBDetector(["bb_attack_menu", "scouting"])
        is_scouting = lambda img: img is scouting_frame
        expected_taps = 1

    clock = FakeClock()
    result, returned = bb_navigate_to_scouting(
        device,
        detector,
        is_scouting_fn=is_scouting,
        dry_run=False,
        settle_s=1.0,
        clock=clock,
        sleep=clock.sleep,
    )

    assert result.status == "portrait"
    assert result.taps == expected_taps
    assert len(device.taps) == expected_taps
    assert returned is None


@pytest.mark.parametrize(
    "states,dry_run,expected_status,expected_taps,expected_shots",
    [
        (["bb_result", "unknown", "bb_home"], False, "home", 1, 3),
        (["bb_home"], False, "home", 0, 1),
        (["bb_result", "unknown"], False, "timeout", 1, 4),
        (["bb_result"], True, "dry_run_nav", 0, 1),
        (["bb_attack_menu"], False, "timeout", 0, 1),
        (["unknown"], False, "timeout", 0, 1),
    ],
)
def test_bb_tap_return_home_cases(
    landscape_frame,
    states,
    dry_run,
    expected_status,
    expected_taps,
    expected_shots,
    caplog,
):
    device = ScriptedDevice([landscape_frame])
    detector = ScriptedBBDetector(states)
    clock = FakeClock()

    with caplog.at_level(logging.INFO, logger="builder_base.navigation"):
        result = bb_tap_return_home(
            device,
            detector,
            dry_run=dry_run,
            timeout_s=3.0,
            poll_s=1.0,
            clock=clock,
            sleep=clock.sleep,
        )

    assert result.status == expected_status
    assert result.taps == expected_taps
    assert device.taps == [BB_BUTTONS["bb_result"]] * expected_taps
    assert device.screenshots == expected_shots
    assert clock.now <= 3.0
    if dry_run:
        assert "akan tap Return Home" in caplog.text


def test_bb_tap_return_home_result_available_only_and_portrait_and_stalled_clock(
    landscape_frame, portrait_frame
):
    # available=False tetapi result_available=True -> tetap boleh deteksi bb_result (dry-run 0 tap).
    det_res_only = ScriptedBBDetector(
        ["bb_result"], available=False, result_available=True
    )
    dev1 = ScriptedDevice([landscape_frame])
    res1 = bb_tap_return_home(dev1, det_res_only, dry_run=True)
    assert res1.status == "dry_run_nav"
    assert dev1.taps == []

    # available=True tetapi result_available=False -> detector_unavailable, 0 device call.
    det_no_res = ScriptedBBDetector(
        ["bb_result"], available=True, result_available=False
    )
    res_no = bb_tap_return_home(object(), det_no_res)  # type: ignore[arg-type]
    assert res_no.status == "detector_unavailable"

    # Portrait di awal dan setelah tap.
    dev_p0 = ScriptedDevice([portrait_frame])
    res_p0 = bb_tap_return_home(dev_p0, ScriptedBBDetector(["bb_result"]), dry_run=False)
    assert res_p0.status == "portrait" and dev_p0.taps == []

    dev_p1 = ScriptedDevice([landscape_frame, portrait_frame])
    res_p1 = bb_tap_return_home(
        dev_p1,
        ScriptedBBDetector(["bb_result", "bb_home"]),
        dry_run=False,
        timeout_s=3.0,
        poll_s=1.0,
        clock=FakeClock(),
        sleep=lambda _: None,
    )
    assert res_p1.status == "portrait" and res_p1.taps == 1

    # Stalled clock tetap bounded.
    dev_stalled = ScriptedDevice([landscape_frame])
    res_stalled = bb_tap_return_home(
        dev_stalled,
        ScriptedBBDetector(["bb_result", "unknown"]),
        dry_run=False,
        timeout_s=3.0,
        poll_s=1.0,
        clock=lambda: 0.0,
        sleep=lambda _: None,
    )
    assert res_stalled.status == "timeout"
    assert dev_stalled.screenshots == 4


def test_bb_nav_result_is_frozen():
    res = BBNavResult("home", 0, 0, "bb_home", "ok")
    with pytest.raises(FrozenInstanceError):
        res.status = "timeout"  # type: ignore[misc]
