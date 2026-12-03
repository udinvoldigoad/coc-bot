"""Kontrak data & interface antar modul.

ATURAN: file ini milik Claude (owner arsitektur). Agent lain JANGAN mengubahnya.
Kalau butuh field/fungsi baru, tulis usulan di `NOTES_<folder>.md` di folder kamu.

Alur pipeline:
    device.zoom_out()
    device.screenshot()
      -> vision.analyze_base(img)          -> BaseAnalysis
         (kalau base.zoom_ok False: device.zoom_out(), screenshot & analisis ulang)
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


# ---------- Layar / kalibrasi ----------

REFERENCE_SIZE: tuple[int, int] = (2400, 1080)  # resolusi referensi fixture (20:9)


class Corner(str, Enum):
    """Sudut layar sebagai jangkar posisi elemen UI."""

    TOP_LEFT = "TOP_LEFT"
    TOP_RIGHT = "TOP_RIGHT"
    BOTTOM_LEFT = "BOTTOM_LEFT"
    BOTTOM_RIGHT = "BOTTOM_RIGHT"


@dataclass(frozen=True)
class ScreenProfile:
    """Kalibrasi satu device: skala & offset untuk memetakan koordinat referensi ke layar.

    Elemen UI (tombol, bar army) dipetakan RELATIF KE SUDUT TERDEKAT: jarak dari
    sudut di layar referensi dikali `scale`, lalu diukur dari sudut yang sama di
    layar device (setelah `insets`). Jadi UI tetap benar di rasio layar lain.

    - screen_size     : (w, h) layar device
    - reference_size  : (w, h) layar referensi tempat koordinat/template dibuat
    - ui_scale        : skala UI hasil kalibrasi; None = tinggi area aman / tinggi referensi
    - insets          : offset kalibrasi (kiri, atas, kanan, bawah) mis. notch / safe area
    - template_scale_factors : pengali di sekitar `scale` untuk template matching multi-skala
    """

    screen_size: tuple[int, int]
    reference_size: tuple[int, int] = REFERENCE_SIZE
    ui_scale: float | None = None
    insets: tuple[int, int, int, int] = (0, 0, 0, 0)
    template_scale_factors: tuple[float, ...] = (0.9, 1.0, 1.1)
    name: str = ""

    def __post_init__(self) -> None:
        if min(*self.screen_size, *self.reference_size) <= 0:
            raise ValueError("screen_size dan reference_size harus > 0")
        if min(self.insets) < 0:
            raise ValueError(f"insets tidak boleh negatif: {self.insets}")
        left, top, right, bottom = self.insets
        if left + right >= self.screen_size[0] or top + bottom >= self.screen_size[1]:
            raise ValueError(f"insets terlalu besar untuk layar {self.screen_size}")
        if self.ui_scale is not None and self.ui_scale <= 0:
            raise ValueError(f"ui_scale harus > 0, dapat {self.ui_scale}")
        if not self.template_scale_factors or min(self.template_scale_factors) <= 0:
            raise ValueError("template_scale_factors harus berisi angka > 0")

    @property
    def scale(self) -> float:
        if self.ui_scale is not None:
            return self.ui_scale
        _, top, _, bottom = self.insets
        return (self.screen_size[1] - top - bottom) / self.reference_size[1]

    def template_scales(self) -> list[float]:
        """Daftar skala yang dicoba saat template matching (urut naik)."""
        return sorted(self.scale * f for f in self.template_scale_factors)

    def nearest_corner(self, ref_point: Point) -> Corner:
        rw, rh = self.reference_size
        right = ref_point[0] >= rw / 2
        bottom = ref_point[1] >= rh / 2
        if bottom:
            return Corner.BOTTOM_RIGHT if right else Corner.BOTTOM_LEFT
        return Corner.TOP_RIGHT if right else Corner.TOP_LEFT

    def to_screen(self, ref_point: Point, corner: Corner | None = None) -> Point:
        """Petakan titik referensi ke layar device, dijangkar ke `corner` (default: terdekat)."""
        corner = corner or self.nearest_corner(ref_point)
        rw, rh = self.reference_size
        w, h = self.screen_size
        left, top, right, bottom = self.insets
        s = self.scale
        if corner in (Corner.TOP_LEFT, Corner.BOTTOM_LEFT):
            x = left + ref_point[0] * s
        else:
            x = w - right - (rw - ref_point[0]) * s
        if corner in (Corner.TOP_LEFT, Corner.TOP_RIGHT):
            y = top + ref_point[1] * s
        else:
            y = h - bottom - (rh - ref_point[1]) * s
        return (round(x), round(y))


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
    """Hasil analisis satu screenshot base musuh.

    Vision WAJIB mengisi `zoom_ok` dan `hidden_bottom` (tidak ada default):

    - `zoom_ok`: False kalau batas deploy KIRI, KANAN, atau ATAS terpotong, artinya
      kamera belum zoom out maksimal. Pipeline lalu memanggil `device.zoom_out()`,
      screenshot ulang, dan analisis ulang. Batas bawah TIDAK ikut dinilai di sini.
    - `hidden_bottom`: True kalau ujung bawah base tertutup bar troop. Di layar 20:9
      dengan zoom out maksimal ini NORMAL (bukan error); strategy perlu tahu bahwa
      deteksi/spawn point di area bawah bisa tidak lengkap. Kalau perlu melihatnya,
      pakai `device.pan(...)`.
    """

    screen_size: tuple[int, int]            # (w, h)
    town_hall: Detection | None
    zoom_ok: bool
    hidden_bottom: bool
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
    `ready` TIDAK menyatakan status hero ability (siap/belum); itu `ability_ready`.

    `ability_ready`: status ability hero yang sudah di-deploy.
    True = ability bisa diaktifkan sekarang, False = belum siap / sudah dipakai,
    None = bukan hero atau status tidak diketahui (vision belum bisa membaca).
    Hanya slot `kind="hero"` yang boleh bernilai True/False.
    """

    name: str           # "valkyrie", "lightning", "archer_queen", ...
    kind: UnitKind
    count: int
    slot_pos: Point     # posisi tombol slot di bar bawah
    ready: bool = True
    ability_ready: bool | None = None

    def __post_init__(self) -> None:
        if self.ability_ready is not None and self.kind != "hero":
            raise ValueError(f"ability_ready hanya untuk hero, slot {self.name} kind={self.kind}")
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

    `end` = timeline selesai: executor BERHENTI mengirim aksi. BUKAN perintah menekan
    tombol Akhiri Serangan; battle tetap berjalan sampai selesai sendiri.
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
    def zoom_out(self) -> None:
        """Zoom out maksimal (dipanggil sebelum screenshot untuk analisis base)."""
        ...
    def pan(self, dx: int, dy: int) -> None:
        """Geser kamera: konten layar ikut bergeser (dx, dy) piksel, seperti jari digeser
        sejauh itu. Implementasi: swipe PELAN tanpa fling (kamera berhenti tepat saat
        jari diangkat), jadi geseran bisa diprediksi."""
        ...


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
