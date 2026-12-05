"""Builder Base 2.0 (Desa Tukang) 2-stage battle state machine & outcome polling.

State machine ini hanya mencatat siklus hidup battle dan melakukan polling screenshot
tanpa pernah mengirim tap ke device (termasuk saat timeout atau abort).

Alur utama:
- 1-stage (BH1-BH5 atau Stage 1 < 100%):
    BB_HOME -> BB_MATCHING -> STAGE_1_SCOUTING -> STAGE_1_ATTACKING -> BB_RESULT -> BB_HOME
- 2-stage (BH6-BH10, Stage 1 mencapai 100%):
    ... -> STAGE_1_ATTACKING -> STAGE_2_TRANSITION -> STAGE_2_SCOUTING
        -> STAGE_2_ATTACKING -> BB_RESULT -> BB_HOME
- Jalur aman dry-run / abort: setiap state aktif dapat kembali ke BB_HOME.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
import math
import time
from typing import Any, Callable, Protocol, runtime_checkable

from builder_base.config import BB_STAGE_WAIT_TIMEOUT_S
from core.contracts import Device, Image, Point

logger = logging.getLogger(__name__)


class BBBotState(str, Enum):
    BB_HOME = "BB_HOME"
    BB_MATCHING = "BB_MATCHING"
    STAGE_1_SCOUTING = "STAGE_1_SCOUTING"
    STAGE_1_ATTACKING = "STAGE_1_ATTACKING"
    STAGE_2_TRANSITION = "STAGE_2_TRANSITION"
    STAGE_2_SCOUTING = "STAGE_2_SCOUTING"
    STAGE_2_ATTACKING = "STAGE_2_ATTACKING"
    BB_RESULT = "BB_RESULT"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class BBStateEvent:
    previous: str
    current: str
    timestamp: float
    reason: str


VALID_TRANSITIONS: dict[BBBotState, frozenset[BBBotState]] = {
    BBBotState.BB_HOME: frozenset((
        BBBotState.BB_MATCHING,
        BBBotState.STAGE_1_SCOUTING,
    )),
    BBBotState.BB_MATCHING: frozenset((
        BBBotState.STAGE_1_SCOUTING,
        BBBotState.BB_HOME,
    )),
    BBBotState.STAGE_1_SCOUTING: frozenset((
        BBBotState.STAGE_1_ATTACKING,
        BBBotState.BB_HOME,
    )),
    BBBotState.STAGE_1_ATTACKING: frozenset((
        BBBotState.STAGE_2_TRANSITION,
        BBBotState.BB_RESULT,
        BBBotState.BB_HOME,
    )),
    BBBotState.STAGE_2_TRANSITION: frozenset((
        BBBotState.STAGE_2_SCOUTING,
        BBBotState.BB_RESULT,
        BBBotState.BB_HOME,
    )),
    BBBotState.STAGE_2_SCOUTING: frozenset((
        BBBotState.STAGE_2_ATTACKING,
        BBBotState.BB_RESULT,
        BBBotState.BB_HOME,
    )),
    BBBotState.STAGE_2_ATTACKING: frozenset((
        BBBotState.BB_RESULT,
        BBBotState.BB_HOME,
    )),
    BBBotState.BB_RESULT: frozenset((
        BBBotState.BB_HOME,
    )),
}

_STAGE_2_STATES: frozenset[BBBotState] = frozenset((
    BBBotState.STAGE_2_TRANSITION,
    BBBotState.STAGE_2_SCOUTING,
    BBBotState.STAGE_2_ATTACKING,
))


class BBBattleStateMachine:
    """State machine 2-stage untuk Builder Base 2.0 tanpa aksi device."""

    VALID_TRANSITIONS: dict[BBBotState, frozenset[BBBotState]] = VALID_TRANSITIONS

    def __init__(
        self,
        initial_state: BBBotState = BBBotState.BB_HOME,
        *,
        dry_run: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(initial_state, BBBotState):
            raise ValueError(f"Invalid initial Builder Base state: {initial_state!r}")
        self._state: BBBotState = initial_state
        self._history: list[BBStateEvent] = []
        self._stage_reached: int = 2 if initial_state in _STAGE_2_STATES else 1
        self.dry_run = dry_run
        self._clock = clock

    @property
    def state(self) -> BBBotState:
        return self._state

    @property
    def history(self) -> list[BBStateEvent]:
        return list(self._history)

    @property
    def stage_reached(self) -> int:
        return self._stage_reached

    def can_transition(self, target: BBBotState) -> bool:
        return isinstance(target, BBBotState) and target in self.VALID_TRANSITIONS[self._state]

    def transition(self, target: BBBotState, reason: str = "") -> BBStateEvent:
        if not self.can_transition(target):
            raise ValueError(f"Illegal Builder Base transition: {self._state.value} -> {target!r}")
        previous = self._state
        event = BBStateEvent(
            previous=previous,
            current=target,
            timestamp=self._clock(),
            reason=reason,
        )
        self._history.append(event)
        self._state = target
        if previous == BBBotState.BB_HOME and target in (
            BBBotState.BB_MATCHING,
            BBBotState.STAGE_1_SCOUTING,
        ):
            self._stage_reached = 1
        elif target in _STAGE_2_STATES:
            self._stage_reached = 2
        logger.info(
            "BB state %s -> %s (stage=%d, dry_run=%s): %s",
            previous.value,
            target.value,
            self._stage_reached,
            self.dry_run,
            reason,
        )
        return event

    def abort(self, reason: str = "abort") -> BBStateEvent | None:
        """Transisi aman kembali ke BB_HOME dari state aktif mana pun."""
        if self._state == BBBotState.BB_HOME:
            return None
        return self.transition(BBBotState.BB_HOME, reason=reason)


@runtime_checkable
class BBScreenObservationLike(Protocol):
    state: str
    action_pos: Point | None


@runtime_checkable
class BBScreenDetectorProtocol(Protocol):
    """Duck-typed protocol untuk detector layar Builder Base (tanpa import ke screen_state)."""

    @property
    def available(self) -> bool: ...

    @property
    def result_available(self) -> bool: ...

    def classify(self, frame: Image, *args: Any, **kwargs: Any) -> BBScreenObservationLike: ...

    def is_result_screen(self, frame: Image) -> bool: ...


def _is_portrait(frame: Image) -> bool:
    shape = getattr(frame, "shape", None)
    return shape is not None and len(shape) >= 2 and shape[0] > shape[1]


def _detector_can_check_result(detector: Any) -> bool:
    if detector is None:
        return False
    res_avail = getattr(detector, "result_available", None)
    if res_avail is not None:
        return bool(res_avail)
    avail = getattr(detector, "available", None)
    if avail is not None:
        return bool(avail)
    return True


def _is_bb_result_screen(detector: Any, frame: Image) -> bool:
    if not _detector_can_check_result(detector):
        return False
    is_result = getattr(detector, "is_result_screen", None)
    if callable(is_result):
        return bool(is_result(frame))
    classify = getattr(detector, "classify", None)
    if callable(classify):
        obs = classify(frame)
        return getattr(obs, "state", None) == "bb_result"
    return False


def wait_stage_outcome(
    device: Device,
    detector: Any,
    *,
    is_stage2_scouting_fn: Callable[[Image], bool] | None = None,
    timeout_s: float = BB_STAGE_WAIT_TIMEOUT_S,
    poll_s: float = 1.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[str, Image | None]:
    """Poll hasil setelah deploy Stage 1/2 selesai tanpa pernah men-tap device.

    Mengembalikan:
    - ``("result", frame)`` jika layar hasil BB terdeteksi.
    - ``("stage_2", frame)`` jika ``is_stage2_scouting_fn`` mendeteksi layar scouting Stage 2.
    - ``("portrait", None)`` jika frame berorientasi portrait.
    - ``("timeout", None)`` jika melewati ``timeout_s`` atau budget iterasi.
    """
    if not math.isfinite(timeout_s) or timeout_s < 0:
        raise ValueError("timeout_s must be finite and >= 0")
    if not math.isfinite(poll_s) or poll_s <= 0:
        raise ValueError("poll_s must be finite and > 0")

    deadline = clock() + timeout_s
    max_sleeps = math.ceil(timeout_s / poll_s) if timeout_s > 0 else 0

    for attempt in range(max_sleeps + 1):
        frame = device.screenshot()
        if _is_portrait(frame):
            logger.warning("BB wait_stage_outcome berhenti: layar portrait terdeteksi")
            return "portrait", None
        if _is_bb_result_screen(detector, frame):
            logger.info("BB wait_stage_outcome: layar result terdeteksi")
            return "result", frame
        if is_stage2_scouting_fn is not None and is_stage2_scouting_fn(frame):
            logger.info("BB wait_stage_outcome: layar scouting Stage 2 terdeteksi")
            return "stage_2", frame
        if attempt >= max_sleeps:
            break
        remaining = deadline - clock()
        if remaining <= 0:
            break
        sleep(min(poll_s, remaining))

    logger.info("BB wait_stage_outcome: batas waktu %.1fs tercapai", timeout_s)
    return "timeout", None
