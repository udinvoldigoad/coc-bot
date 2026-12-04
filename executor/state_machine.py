"""Battle lifecycle bookkeeping and screenshot polling, with no device actions.

An Action('end') only ends the action timeline. Stay ATTACKING until a result
screen is detected or an explicit timeout/abort is recorded. RESULT -> HOME
records return-to-village handling by the caller; dry runs only log this event.
This scaffold never taps, including on timeout, abort, or return home.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
import math
import time
from typing import Callable, Protocol

from core.contracts import Device, Image

logger = logging.getLogger(__name__)


class BotState(str, Enum):
    SCOUTING = "SCOUTING"
    ATTACKING = "ATTACKING"
    RESULT = "RESULT"
    HOME = "HOME"


@dataclass(frozen=True)
class StateEvent:
    previous: BotState
    current: BotState
    timestamp: float
    reason: str


class BattleStateMachine:
    _TRANSITIONS = {
        BotState.SCOUTING: frozenset((BotState.SCOUTING, BotState.ATTACKING)),
        BotState.ATTACKING: frozenset((BotState.RESULT, BotState.HOME)),
        BotState.RESULT: frozenset((BotState.HOME,)),
        BotState.HOME: frozenset((BotState.SCOUTING,)),
    }

    def __init__(self, *, dry_run: bool = True, clock: Callable[[], float] = time.monotonic):
        self._state = BotState.SCOUTING
        self._history: list[StateEvent] = []
        self.dry_run = dry_run
        self._clock = clock

    @property
    def state(self) -> BotState:
        return self._state

    @property
    def history(self) -> tuple[StateEvent, ...]:
        return tuple(self._history)

    def transition(self, target: BotState, reason: str = "") -> StateEvent:
        if not isinstance(target, BotState) or target not in self._TRANSITIONS[self.state]:
            raise ValueError(f"Illegal battle transition: {self.state} -> {target}")
        event = StateEvent(self.state, target, self._clock(), reason)
        self._history.append(event)
        self._state = target
        logger.info("Battle state %s -> %s (dry_run=%s): %s",
                    event.previous.value, target.value, self.dry_run, reason)
        return event


class ResultDetector(Protocol):
    def is_result_screen(self, img: Image) -> bool: ...


def wait_for_result(
    device: Device,
    detector: ResultDetector,
    timeout_s: float,
    poll_s: float,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Check immediately, then poll up to the deadline (inclusive).

    Zero timeout permits one immediate screenshot. Sleeps never exceed the
    remaining timeout. Device/detector exceptions propagate to the caller for
    explicit abort handling; this helper never changes state or sends actions.
    """
    if not math.isfinite(timeout_s) or timeout_s < 0:
        raise ValueError("timeout_s must be finite and >= 0")
    if not math.isfinite(poll_s) or poll_s <= 0:
        raise ValueError("poll_s must be finite and > 0")
    deadline = clock() + timeout_s
    first = True
    while first or clock() <= deadline:
        first = False
        if detector.is_result_screen(device.screenshot()):
            return True
        remaining = deadline - clock()
        if remaining <= 0:
            return False
        sleep(min(poll_s, remaining))
    return False
