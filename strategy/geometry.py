"""Helper geometri bersama untuk planner LLM dan rule-based."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from core.contracts import ArmySlot, BaseAnalysis, Detection, Point, Side, SpawnPoint

from . import config


def troop_bar_top(base: BaseAnalysis, army: list[ArmySlot]) -> int | None:
    """Batas atas bar troop (y), atau None kalau tidak diketahui (army kosong)."""
    if not army:
        return None
    margin = round(config.TROOP_BAR_MARGIN_REF * base.screen_size[1] / config.REFERENCE_HEIGHT)
    return min(s.slot_pos[1] for s in army) - margin


def usable_spawn_points(base: BaseAnalysis, army: list[ArmySlot]) -> list[SpawnPoint]:
    """Spawn point yang aman ditap.

    Kalau `hidden_bottom`, spawn point yang jatuh di area bar troop dibuang: tap di sana
    mengenai slot army, bukan battlefield.
    """
    if not base.hidden_bottom:
        return list(base.spawn_points)
    top = troop_bar_top(base, army)
    if top is None:
        return list(base.spawn_points)
    return [sp for sp in base.spawn_points if sp.pos[1] < top]


def centroid(points: Iterable[Point]) -> Point | None:
    pts = list(points)
    if not pts:
        return None
    return (round(sum(p[0] for p in pts) / len(pts)), round(sum(p[1] for p in pts) / len(pts)))


def core_target(base: BaseAnalysis) -> Point | None:
    if base.core_center is not None:
        return base.core_center
    if base.town_hall is not None:
        return base.town_hall.bbox.center
    return None


def main_side(spawns: Iterable[SpawnPoint]) -> Side | None:
    """Sisi yang paling sering dipakai (seri: yang muncul pertama)."""
    counts = Counter(sp.side for sp in spawns)
    return counts.most_common(1)[0][0] if counts else None


def path_point(origin: Point, target: Point, n: int, segments: int = config.PATH_SEGMENTS) -> Point:
    """Titik n/segments di jalur origin -> target."""
    f = n / segments
    return (round(origin[0] + (target[0] - origin[0]) * f), round(origin[1] + (target[1] - origin[1]) * f))


def _dist_to_segment(p: Point, a: Point, b: Point) -> float:
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    seg2 = dx * dx + dy * dy
    t = 0.0 if seg2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg2))
    cx, cy = ax + t * dx, ay + t * dy
    return ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5


def defenses_by_path_distance(base: BaseAnalysis, origin: Point, target: Point) -> list[Detection]:
    """Defense diurutkan dari yang paling dekat jalur origin -> target."""
    return sorted(base.defenses, key=lambda d: _dist_to_segment(d.bbox.center, origin, target))


# ---------- Deploy tersebar ----------

SIDE_ABBR: dict[Side, str] = {
    Side.TOP_LEFT: "TL", Side.TOP_RIGHT: "TR", Side.BOTTOM_LEFT: "BL", Side.BOTTOM_RIGHT: "BR",
}
_SIDE_BY_NAME: dict[str, Side] = {**{v: k for k, v in SIDE_ABBR.items()}, **{s.value: s for s in Side}}


def parse_side(value: object) -> Side | None:
    """"BL" / "BOTTOM_LEFT" / "bottom-left" -> Side; selain itu None."""
    if not isinstance(value, str):
        return None
    return _SIDE_BY_NAME.get(value.strip().upper().replace("-", "_").replace(" ", "_"))


def side_spawns_sorted(spawns: Iterable[SpawnPoint], side: Side) -> list[SpawnPoint]:
    """Spawn point satu sisi, urut sepanjang sisi.

    Tiap sisi deploy adalah tepi diagonal belah ketupat, jadi x berubah monoton
    sepanjang sisi: urut x (lalu y) = urut sepanjang sisi.
    """
    return sorted((sp for sp in spawns if sp.side == side), key=lambda sp: (sp.pos[0], sp.pos[1], sp.id))


def split_count(count: int, parts: int) -> list[int]:
    """Bagi `count` ke maksimal `parts` bagian hampir sama, tanpa bagian 0."""
    parts = max(1, min(parts, count))
    q, r = divmod(count, parts)
    return [q + (1 if i < r else 0) for i in range(parts)]


def spread_window(ordered: list[SpawnPoint], count: int, anchor: SpawnPoint | None = None,
                  max_points: int = config.SPREAD_MAX_POINTS) -> list[SpawnPoint]:
    """Pilih maksimal `max_points` spawn point BERSEBELAHAN dari `ordered` (sudah urut sepanjang sisi).

    Jendela dipusatkan di `anchor` (kalau ada di `ordered`), selain itu di tengah sisi.
    Jumlah titik juga dibatasi `count` supaya tidak ada titik dengan count 0.
    """
    if not ordered:
        return []
    k = max(1, min(max_points, len(ordered), count))
    center = ordered.index(anchor) if anchor in ordered else len(ordered) // 2
    start = max(0, min(center - k // 2, len(ordered) - k))
    return ordered[start:start + k]


def spread_deploy(points: list[SpawnPoint], count: int) -> list[tuple[SpawnPoint, int]]:
    """Pasangkan titik dengan bagian count (titik berlebih dibuang, count total tetap)."""
    return list(zip(points, split_count(count, len(points))))
