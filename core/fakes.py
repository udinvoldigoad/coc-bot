"""Fake implementasi tiap interface di `core.contracts`, untuk testing tanpa modul asli.

Contoh:
    from core.fakes import FakeDevice, FakeVision, FakeStrategy, FakeExecutor
    device = FakeDevice(frames=[cv2.imread("tests/fixtures/bases/xxx.png")])
    vision = FakeVision()                       # pakai sample_base()/sample_army()
    plan = FakeStrategy().plan_attack(vision.analyze_base(device.screenshot()), vision.detect_army(None))
    FakeExecutor().execute(plan, vision.detect_army(None), device, dry_run=False)
    assert device.taps

Catatan: frame default FakeDevice hanyalah buffer hitam kosong (placeholder),
BUKAN pengganti screenshot asli. Untuk test vision, pakai fixture di tests/fixtures/.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .contracts import (
    Action,
    ArmySlot,
    BaseAnalysis,
    BattlePlan,
    BBox,
    Corner,
    Detection,
    Device,
    Image,
    Loot,
    REFERENCE_SIZE,
    Point,
    ScreenProfile,
    Side,
    SpawnPoint,
)


def scale_point(p: Point, screen_size: tuple[int, int]) -> Point:
    """Regangkan titik dari resolusi referensi ke `screen_size` (proporsional per sumbu).

    Hanya untuk data contoh battlefield di sini. Posisi elemen UI WAJIB pakai
    `ScreenProfile.to_screen` (relatif ke sudut terdekat).
    """
    w, h = screen_size
    rw, rh = REFERENCE_SIZE
    return (round(p[0] * w / rw), round(p[1] * h / rh))


def _scale_bbox(x: int, y: int, bw: int, bh: int, screen_size: tuple[int, int]) -> BBox:
    x1, y1 = scale_point((x, y), screen_size)
    x2, y2 = scale_point((x + bw, y + bh), screen_size)
    return BBox(x1, y1, max(1, x2 - x1), max(1, y2 - y1))


# ---------- Sample data (koordinat referensi 2400x1080, diskalakan) ----------

_REF_SPAWNS: dict[Side, list[Point]] = {
    Side.TOP_LEFT: [(700, 300), (850, 200)],
    Side.TOP_RIGHT: [(1550, 200), (1700, 300)],
    Side.BOTTOM_LEFT: [(700, 780), (850, 880)],
    Side.BOTTOM_RIGHT: [(1550, 880), (1700, 780)],
}


def sample_base(
    screen_size: tuple[int, int] = REFERENCE_SIZE,
    zoom_ok: bool = True,
    hidden_bottom: bool = True,
) -> BaseAnalysis:
    """BaseAnalysis contoh yang valid: TH di tengah, 2 defense, 8 spawn point.

    Default meniru kondisi normal 20:9 zoom out maksimal: zoom_ok=True,
    hidden_bottom=True (ujung bawah tertutup bar troop).
    """
    spawns: list[SpawnPoint] = []
    for side, pts in _REF_SPAWNS.items():
        for p in pts:
            spawns.append(SpawnPoint(id=len(spawns), pos=scale_point(p, screen_size), side=side))
    return BaseAnalysis(
        screen_size=screen_size,
        town_hall=Detection("TownHall", _scale_bbox(1150, 490, 100, 100, screen_size), 0.95),
        zoom_ok=zoom_ok,
        hidden_bottom=hidden_bottom,
        defenses=[
            Detection("AirDefense", _scale_bbox(1000, 400, 70, 70, screen_size), 0.88),
            Detection("WizardTower", _scale_bbox(1300, 600, 60, 60, screen_size), 0.81),
        ],
        spawn_points=spawns,
        core_center=scale_point((1200, 540), screen_size),
        weak_side=Side.BOTTOM_LEFT,
        loot=Loot(gold=350_000, elixir=320_000, dark_elixir=2_500),
    )


def sample_army(screen_size: tuple[int, int] = REFERENCE_SIZE) -> list[ArmySlot]:
    """Bar army contoh: troop, siege, clan castle, hero, spell (satu slot tidak ready).

    Posisi slot dijangkar ke sudut kiri bawah lewat `ScreenProfile` (bar mengalir dari kiri).
    """
    profile = ScreenProfile(screen_size)
    entries: list[tuple[str, str, int, bool]] = [
        ("valkyrie", "troop", 12, True),
        ("wizard", "troop", 8, True),
        ("wall_wrecker", "siege", 1, True),
        ("clan_castle", "clan_castle", 1, True),
        ("barbarian_king", "hero", 1, True),
        ("archer_queen", "hero", 1, False),  # contoh: sedang upgrade
        ("rage", "spell", 2, True),
        ("lightning", "spell", 3, True),
    ]
    return [
        ArmySlot(
            name, kind, count,  # type: ignore[arg-type]
            profile.to_screen((200 + i * 150, 1000), Corner.BOTTOM_LEFT),
            ready,
        )
        for i, (name, kind, count, ready) in enumerate(entries)
    ]


# ---------- Fakes ----------

@dataclass(frozen=True)
class Call:
    name: str
    args: tuple[Any, ...]


class FakeDevice:
    """Device palsu: merekam tap/swipe, screenshot mengembalikan frame yang diberikan.

    `frames` dipakai bergiliran (siklus). Tanpa `frames`, dikembalikan buffer hitam
    seukuran layar (placeholder saja).
    """

    def __init__(
        self,
        frames: Sequence[Image] | None = None,
        screen_size: tuple[int, int] = REFERENCE_SIZE,
    ) -> None:
        self._frames = list(frames or [])
        self._size = screen_size
        self._idx = 0
        self.calls: list[Call] = []

    @property
    def taps(self) -> list[Point]:
        return [c.args for c in self.calls if c.name == "tap"]  # type: ignore[misc]

    @property
    def swipes(self) -> list[tuple[int, int, int, int, int]]:
        return [c.args for c in self.calls if c.name == "swipe"]  # type: ignore[misc]

    def screenshot(self) -> Image:
        self.calls.append(Call("screenshot", ()))
        if not self._frames:
            w, h = self._size
            return np.zeros((h, w, 3), dtype=np.uint8)
        frame = self._frames[self._idx % len(self._frames)]
        self._idx += 1
        return frame

    def tap(self, x: int, y: int) -> None:
        self.calls.append(Call("tap", (x, y)))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        self.calls.append(Call("swipe", (x1, y1, x2, y2, duration_ms)))

    def screen_size(self) -> tuple[int, int]:
        return self._size

    def zoom_out(self) -> None:
        self.calls.append(Call("zoom_out", ()))

    @property
    def zoom_outs(self) -> int:
        return sum(1 for c in self.calls if c.name == "zoom_out")

    def pan(self, dx: int, dy: int) -> None:
        self.calls.append(Call("pan", (dx, dy)))

    @property
    def pans(self) -> list[tuple[int, int]]:
        return [c.args for c in self.calls if c.name == "pan"]  # type: ignore[misc]


class FakeVision:
    """Vision palsu: mengembalikan BaseAnalysis/army yang disiapkan dan merekam input.

    `base` boleh satu BaseAnalysis atau urutan BaseAnalysis: tiap panggilan
    `analyze_base` mengambil elemen berikutnya, elemen terakhir dipakai terus.
    Berguna untuk mensimulasikan zoom_ok=False -> zoom_out -> zoom_ok=True.
    """

    def __init__(
        self,
        base: BaseAnalysis | Sequence[BaseAnalysis] | None = None,
        army: list[ArmySlot] | None = None,
    ) -> None:
        if base is None:
            self.bases: list[BaseAnalysis] = [sample_base()]
        elif isinstance(base, BaseAnalysis):
            self.bases = [base]
        else:
            self.bases = list(base)
            if not self.bases:
                raise ValueError("FakeVision butuh minimal satu BaseAnalysis")
        self.army = army if army is not None else sample_army()
        self.analyzed: list[Image] = []
        self.army_requests: list[Image] = []

    @property
    def base(self) -> BaseAnalysis:
        """BaseAnalysis terakhir di urutan (yang dipakai terus setelah urutan habis)."""
        return self.bases[-1]

    def analyze_base(self, img: Image) -> BaseAnalysis:
        idx = min(len(self.analyzed), len(self.bases) - 1)
        self.analyzed.append(img)
        return self.bases[idx]

    def detect_army(self, img: Image) -> list[ArmySlot]:
        self.army_requests.append(img)
        return list(self.army)


class FakeStrategy:
    """Strategy palsu: kembalikan `plan` jika diberikan, kalau tidak buat plan sederhana.

    Plan default: deploy semua slot non-spell yang ready di spawn point sisi lemah
    (atau sisi spawn pertama), cast spell ready ke core_center / TH, lalu `end`.
    """

    STEP_MS = 500

    def __init__(self, plan: BattlePlan | None = None) -> None:
        self.plan = plan
        self.requests: list[tuple[BaseAnalysis, list[ArmySlot]]] = []

    def plan_attack(self, base: BaseAnalysis, army: list[ArmySlot]) -> BattlePlan:
        self.requests.append((base, list(army)))
        if self.plan is not None:
            return self.plan
        return self._default_plan(base, army)

    def _default_plan(self, base: BaseAnalysis, army: list[ArmySlot]) -> BattlePlan:
        actions: list[Action] = []
        t = 0
        side = base.weak_side or (base.spawn_points[0].side if base.spawn_points else None)
        spawns = base.spawn_points_on(side) if side is not None else []
        target = base.core_center or (base.town_hall.bbox.center if base.town_hall else None)

        usable = [s for s in army if s.ready and s.count > 0]
        if spawns:
            for i, slot in enumerate(s for s in usable if s.kind != "spell"):
                pos = spawns[i % len(spawns)].pos
                actions.append(Action(t, "deploy", slot.name, pos, slot.count, f"deploy di {side.value}"))
                t += self.STEP_MS
        if target is not None:
            for slot in (s for s in usable if s.kind == "spell"):
                actions.append(Action(t, "spell", slot.name, target, slot.count, "spell ke core"))
                t += self.STEP_MS
        actions.append(Action(t, "end"))
        return BattlePlan(actions, reasoning="FakeStrategy default plan")


class FakeExecutor:
    """Executor palsu: merekam plan. Dengan dry_run=False, tap device sesuai urutan action.

    Tidak ada sleep: `t_ms` hanya dicatat, tidak ditunggu.
    """

    def __init__(self) -> None:
        self.executed: list[tuple[BattlePlan, bool]] = []

    def execute(
        self,
        plan: BattlePlan,
        army: list[ArmySlot],
        device: Device,
        dry_run: bool = True,
    ) -> None:
        self.executed.append((plan, dry_run))
        if dry_run:
            return
        slots = {s.name: s for s in army}
        for a in plan.actions:
            if a.type in ("deploy", "spell"):
                slot = slots[a.unit]  # type: ignore[index]
                device.tap(*slot.slot_pos)
                for _ in range(a.count):
                    device.tap(*a.pos)  # type: ignore[misc]
            elif a.type == "hero_ability":
                device.tap(*slots[a.unit].slot_pos)  # type: ignore[index]
