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


# ---------- Titik sintetis (spawn di sisi terlalu sedikit) ----------

# Tanda dy/dx tepi tiap sisi (layar: y ke bawah). TL & BR naik ke kanan, TR & BL turun ke kanan.
_EDGE_SIGN: dict[Side, int] = {Side.TOP_LEFT: -1, Side.BOTTOM_RIGHT: -1, Side.TOP_RIGHT: 1, Side.BOTTOM_LEFT: 1}


def _px(base: BaseAnalysis, ref_px: float) -> float:
    return ref_px * base.screen_size[1] / config.REFERENCE_HEIGHT


def deploy_box(base: BaseAnalysis, army: list[ArmySlot]) -> tuple[float, float, float, float]:
    """(x_min, y_min, x_max, y_max) area aman titik sintetis: di dalam layar, di atas bar army."""
    w, h = base.screen_size
    m = _px(base, config.SPREAD_SCREEN_MARGIN_REF)
    bar = troop_bar_top(base, army)
    y_max = bar if bar is not None else h - _px(base, config.SPREAD_BOTTOM_MARGIN_REF)
    return (m, m, w - 1 - m, max(m, min(y_max, h - 1 - m)))


def edge_slope(side: Side, spawns: Iterable[SpawnPoint]) -> float:
    """dy/dx tepi `side`: median |slope| sisi lain yang punya >= 2 spawn (tanda cocok), else config."""
    lo, hi = config.SPREAD_SLOPE_RANGE
    found: list[float] = []
    pts = list(spawns)
    for s in Side:
        o = side_spawns_sorted(pts, s)
        if len(o) < 2:
            continue
        dx, dy = o[-1].pos[0] - o[0].pos[0], o[-1].pos[1] - o[0].pos[1]
        if dx <= 0:
            continue
        sl = dy / dx
        if (sl > 0) == (_EDGE_SIGN[s] > 0) and lo <= abs(sl) <= hi:
            found.append(abs(sl))
    found.sort()
    mag = found[len(found) // 2] if found else config.SPREAD_EDGE_SLOPE
    return _EDGE_SIGN[side] * mag


def _points_on_line(center: tuple[float, float], d: tuple[float, float], k: int, gap: float,
                    box: tuple[float, float, float, float]) -> list[Point]:
    """k titik berjarak `gap` di garis center + t*d (d satuan, dx >= 0), digeser/dirapatkan agar di dalam box."""
    x0, y0, x1, y1 = box
    cx, cy = min(max(center[0], x0), x1), min(max(center[1], y0), y1)
    t_lo, t_hi = -1e9, 1e9
    for c, dc, lo, hi in ((cx, d[0], x0, x1), (cy, d[1], y0, y1)):
        if abs(dc) > 1e-9:
            a, b = (lo - c) / dc, (hi - c) / dc
            t_lo, t_hi = max(t_lo, min(a, b)), min(t_hi, max(a, b))
    span = (k - 1) * gap
    if span > t_hi - t_lo:
        gap = (t_hi - t_lo) / (k - 1)
        start = t_lo
    else:
        start = min(max(-span / 2, t_lo), t_hi - span)
    return [(round(cx + (start + j * gap) * d[0]), round(cy + (start + j * gap) * d[1])) for j in range(k)]


def _unit(dx: float, dy: float) -> tuple[float, float]:
    if dx < 0 or (dx == 0 and dy < 0):
        dx, dy = -dx, -dy
    n = (dx * dx + dy * dy) ** 0.5
    return (dx / n, dy / n)


def line_points(ordered: list[SpawnPoint], k: int, base: BaseAnalysis, army: list[ArmySlot]) -> list[Point]:
    """k titik berjejer sepanjang sisi `ordered` (urut sepanjang sisi), urut x naik.

    - >= 2 spawn: k titik berjarak sama di polyline spawn (ujung = spawn pertama/terakhir).
      Kalau polyline lebih pendek dari (k-1)*gap, garis diperpanjang searah ujung-ujungnya.
    - 1 spawn: garis lewat spawn itu dengan arah tepi sisi (`edge_slope`).
    Semua titik dijepit di `deploy_box` (dalam layar, di atas bar army).
    """
    gap = _px(base, config.SPREAD_GAP_REF)
    box = deploy_box(base, army)
    pts = [sp.pos for sp in ordered]
    if len(pts) >= 2:
        seg = [((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5 for a, b in zip(pts, pts[1:])]
        total = sum(seg)
        if total >= (k - 1) * gap:
            out: list[Point] = []
            for j in range(k):
                target, i = total * j / (k - 1), 0
                while i < len(seg) - 1 and target > seg[i]:
                    target -= seg[i]
                    i += 1
                f = target / seg[i] if seg[i] else 0.0
                a, b = pts[i], pts[i + 1]
                out.append((round(a[0] + (b[0] - a[0]) * f), round(a[1] + (b[1] - a[1]) * f)))
            return out
        d = _unit(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) if total > 0 else None
        center = ((pts[0][0] + pts[-1][0]) / 2, (pts[0][1] + pts[-1][1]) / 2)
    else:
        d, center = None, (float(pts[0][0]), float(pts[0][1]))
    if d is None:
        d = _unit(1.0, edge_slope(ordered[0].side, base.spawn_points))
    return _points_on_line(center, d, k, gap, box)


def spread_targets(ordered: list[SpawnPoint], count: int, base: BaseAnalysis, army: list[ArmySlot],
                   anchor: SpawnPoint | None = None) -> list[tuple[SpawnPoint, int]]:
    """Sebar troop `count` ke min(SPREAD_MAX_POINTS, count) titik berjejer di sisi `ordered`.

    Cukup spawn -> jendela spawn bersebelahan (`spread_window`). Kurang -> titik sintetis
    (`line_points`, SpawnPoint id=-1) supaya count >= SPREAD_MIN_POINTS tetap dapat >= 3 titik.
    """
    if not ordered:
        return []
    k = max(1, min(config.SPREAD_MAX_POINTS, count))
    if len(ordered) >= k:
        return spread_deploy(spread_window(ordered, count, anchor), count)
    side = ordered[0].side
    pts = [SpawnPoint(-1, p, side) for p in line_points(ordered, k, base, army)]
    return spread_deploy(pts, count)
