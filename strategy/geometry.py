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
