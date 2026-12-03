"""Kontrak data & interface antar modul.

ATURAN: file ini milik Claude (owner arsitektur). Agent lain JANGAN mengubahnya.
Kalau butuh field/fungsi baru, tulis usulan di `NOTES_<folder>.md` di folder kamu.

Alur pipeline:
    device.screenshot()
      -> vision.analyze_base(img)          -> BaseAnalysis
      -> vision.detect_army(img)           -> list[ArmySlot]
      -> strategy.plan_attack(base, army)  -> BattlePlan
      -> executor.execute(plan, army, device, dry_run=True)

Untuk testing tanpa modul asli, pakai `core.fakes`.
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

    def __post_init__(self) -> None:
        if self.w <= 0 or self.h <= 0:
            raise ValueError(f"BBox w/h harus > 0, dapat w={self.w} h={self.h}")

    @property
    def center(self) -> Point:
        return (self.x + self.w // 2, self.y + self.h // 2)


@dataclass(frozen=True)
class Detection:
    label: str          # "TownHall", "XBow", "AirDefense", "WizardTower", ...
    bbox: BBox
    confidence: float   # 0.0 - 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence harus 0..1, dapat {self.confidence}")


@dataclass(frozen=True)
class SpawnPoint:
    id: int
    pos: Point
    side: Side


@dataclass(frozen=True)
class Loot:
    """Loot yang tersedia di base musuh (dibaca dari layar scouting)."""

    gold: int = 0
    elixir: int = 0
    dark_elixir: int = 0

    def __post_init__(self) -> None:
        if min(self.gold, self.elixir, self.dark_elixir) < 0:
            raise ValueError(f"loot tidak boleh negatif: {self}")


@dataclass
class BaseAnalysis:
    screen_size: tuple[int, int]            # (w, h)
    town_hall: Detection | None
    defenses: list[Detection] = field(default_factory=list)
    other_buildings: list[Detection] = field(default_factory=list)
    spawn_points: list[SpawnPoint] = field(default_factory=list)
    core_center: Point | None = None
    weak_side: Side | None = None
    loot: Loot = field(default_factory=Loot)

    def spawn_points_on(self, side: Side) -> list[SpawnPoint]:
        """Spawn point di satu sisi, urutan sama seperti `spawn_points`."""
        return [sp for sp in self.spawn_points if sp.side == side]


UnitKind = Literal["troop", "spell", "hero", "siege", "clan_castle"]


@dataclass(frozen=True)
class ArmySlot:
    """Satu slot di bar army bawah layar battle.

    `ready`: True = slot bisa ditap SEKARANG untuk deploy/cast. False = slot
    abu-abu, misalnya hero sedang upgrade atau `count` sudah habis.
    `ready` TIDAK menyatakan status hero ability (siap/belum); itu hal terpisah.
    """

    name: str           # "valkyrie", "lightning", "archer_queen", ...
    kind: UnitKind
    count: int
    slot_pos: Point     # posisi tombol slot di bar bawah
    ready: bool = True

    def __post_init__(self) -> None:
        if self.count < 0:
            raise ValueError(f"count tidak boleh negatif, dapat {self.count}")


# ---------- Strategy output ----------

ActionType = Literal["deploy", "spell", "hero_ability", "wait", "end"]


@dataclass(frozen=True)
class Action:
    """Satu langkah battle timeline.

    - deploy / spell : wajib `unit` dan `pos`, `count` >= 1
    - hero_ability   : wajib `unit` (nama hero)
    - wait / end     : cukup `t_ms`
    """

    t_ms: int                   # waktu relatif dari awal battle
    type: ActionType
    unit: str | None = None     # nama di ArmySlot.name
    pos: Point | None = None    # target / titik spawn
    count: int = 1
    note: str = ""              # alasan singkat (buat ditampilkan di UI timeline)

    def __post_init__(self) -> None:
        if self.t_ms < 0:
            raise ValueError(f"t_ms tidak boleh negatif, dapat {self.t_ms}")
        if self.type in ("deploy", "spell"):
            if self.unit is None or self.pos is None:
                raise ValueError(f"action {self.type} wajib punya unit dan pos")
            if self.count < 1:
                raise ValueError(f"action {self.type} wajib count >= 1")
        elif self.type == "hero_ability" and self.unit is None:
            raise ValueError("action hero_ability wajib punya unit")


@dataclass
class BattlePlan:
    actions: list[Action]
    reasoning: str = ""

    def __post_init__(self) -> None:
        times = [a.t_ms for a in self.actions]
        if any(b < a for a, b in zip(times, times[1:])):
            raise ValueError(f"t_ms action harus tidak menurun, dapat {times}")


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
