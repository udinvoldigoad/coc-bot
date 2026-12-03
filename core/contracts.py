"""Kontrak data & interface antar modul.

ATURAN: file ini milik Claude (owner arsitektur). Agent lain JANGAN mengubahnya.
Kalau butuh field/fungsi baru, tulis usulan di catatan PR, jangan edit langsung.

Alur pipeline:
    device.screenshot()
      -> vision.analyze_base(img)          -> BaseAnalysis
      -> vision.detect_army(img)           -> list[ArmySlot]
      -> strategy.plan_attack(base, army)  -> BattlePlan
      -> executor.execute(plan, army, device, dry_run=True)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    import numpy as np

    Image = np.ndarray  # BGR, hasil cv2 / screencap
else:
    Image = object

Point = tuple[int, int]  # koordinat piksel layar (x, y)


class Side(str, Enum):
    TOP_LEFT = "TOP_LEFT"
    TOP_RIGHT = "TOP_RIGHT"
    BOTTOM_LEFT = "BOTTOM_LEFT"
    BOTTOM_RIGHT = "BOTTOM_RIGHT"


# ---------- Vision output ----------

@dataclass(frozen=True)
class BBox:
    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> Point:
        return (self.x + self.w // 2, self.y + self.h // 2)


@dataclass(frozen=True)
class Detection:
    label: str          # "TownHall", "XBow", "AirDefense", "WizardTower", ...
    bbox: BBox
    confidence: float   # 0.0 - 1.0


@dataclass(frozen=True)
class SpawnPoint:
    id: int
    pos: Point
    side: Side


@dataclass
class BaseAnalysis:
    screen_size: tuple[int, int]            # (w, h)
    town_hall: Detection | None
    defenses: list[Detection] = field(default_factory=list)
    other_buildings: list[Detection] = field(default_factory=list)
    spawn_points: list[SpawnPoint] = field(default_factory=list)
    core_center: Point | None = None
    weak_side: Side | None = None
    loot: dict[str, int] = field(default_factory=dict)  # {"gold":..,"elixir":..,"dark":..}


UnitKind = Literal["troop", "spell", "hero", "siege"]


@dataclass(frozen=True)
class ArmySlot:
    name: str           # "valkyrie", "lightning", "archer_queen", ...
    kind: UnitKind
    count: int
    slot_pos: Point     # posisi tombol slot di bar bawah


# ---------- Strategy output ----------

ActionType = Literal["deploy", "spell", "hero_ability", "wait", "end"]


@dataclass(frozen=True)
class Action:
    t_ms: int                   # waktu relatif dari awal battle
    type: ActionType
    unit: str | None = None     # nama di ArmySlot.name
    pos: Point | None = None    # target / titik spawn
    count: int = 1
    note: str = ""              # alasan singkat (buat ditampilkan di UI timeline)


@dataclass
class BattlePlan:
    actions: list[Action]
    reasoning: str = ""


# ---------- Interface per modul ----------

class Device(Protocol):
    """Diimplementasikan di device/ (Copilot)."""

    def screenshot(self) -> Image: ...
    def tap(self, x: int, y: int) -> None: ...
    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None: ...
    def screen_size(self) -> tuple[int, int]: ...


class Vision(Protocol):
    """Diimplementasikan di vision/ (Codex)."""

    def analyze_base(self, img: Image) -> BaseAnalysis: ...
    def detect_army(self, img: Image) -> list[ArmySlot]: ...


class Strategy(Protocol):
    """Diimplementasikan di strategy/ (Claude)."""

    def plan_attack(self, base: BaseAnalysis, army: list[ArmySlot]) -> BattlePlan: ...


class Executor(Protocol):
    """Diimplementasikan di executor/ (Copilot)."""

    def execute(
        self,
        plan: BattlePlan,
        army: list[ArmySlot],
        device: Device,
        dry_run: bool = True,
    ) -> None: ...
