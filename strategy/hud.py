"""Safe-zone mask HUD: titik deploy/spell/hero tidak boleh jatuh di tombol/teks HUD.

Rect HUD (config.HUD_MASK_REF) didefinisikan di koordinat referensi 2400x1080 dengan
jangkar sudut masing-masing, dipetakan ke layar device lewat `ScreenProfile.to_screen`
(relatif sudut, bukan stretch proporsional).

- Titik deploy (grup sebar satu sisi) yang jatuh di mask digeser SEPANJANG garis sisi itu
  ke titik valid terdekat (di dalam `deploy_box` dan di luar mask), menjaga jarak minimum
  dengan titik lain di grup (kalau tidak bisa: boleh dirapatkan). Garis sisi tidak punya
  titik valid sama sekali -> titik valid terdekat 2D (log warning).
- Titik spell: cukup titik valid terdekat 2D di luar mask.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from core.contracts import ArmySlot, BaseAnalysis, Corner, Point, ScreenProfile, Side, SpawnPoint

from . import config
from .geometry import _EDGE_SIGN, edge_slope, side_spawns_sorted

log = logging.getLogger(__name__)

Rect = tuple[int, int, int, int]  # (x0, y0, x1, y1) layar, inklusif


@dataclass(frozen=True)
class HudRect:
    name: str
    rect: Rect


def map_rect(profile: ScreenProfile, ref: Rect, anchor: object) -> Rect:
    """Petakan rect referensi ke layar sesuai jangkar (lihat config.HUD_MASK_REF)."""
    x0, y0, x1, y1 = ref
    if isinstance(anchor, Corner):
        a = profile.to_screen((x0, y0), anchor)
        b = profile.to_screen((x1, y1), anchor)
        return (a[0], a[1], b[0], b[1])
    if anchor == "TOP_CENTER":
        def cx(x: int) -> int:
            left = profile.to_screen((x, y0), Corner.TOP_LEFT)[0]
            right = profile.to_screen((x, y0), Corner.TOP_RIGHT)[0]
            return round((left + right) / 2)
        ya = profile.to_screen((x0, y0), Corner.TOP_LEFT)[1]
        yb = profile.to_screen((x1, y1), Corner.TOP_LEFT)[1]
        return (cx(x0), ya, cx(x1), yb)
    if anchor == "BOTTOM_FULL":
        a = profile.to_screen((x0, y0), Corner.BOTTOM_LEFT)
        b = profile.to_screen((x1, y1), Corner.BOTTOM_RIGHT)
        return (a[0], a[1], b[0], b[1])
    raise ValueError(f"jangkar HUD tidak dikenal: {anchor!r}")


def hud_rects(screen_size: tuple[int, int], profile: ScreenProfile | None = None) -> list[HudRect]:
    profile = profile or ScreenProfile(screen_size)
    return [HudRect(name, map_rect(profile, ref, anchor)) for name, ref, anchor in config.HUD_MASK_REF]


def hud_hit(p: Point | tuple[float, float], rects: list[HudRect]) -> str | None:
    """Nama rect HUD yang memuat p, atau None."""
    for r in rects:
        x0, y0, x1, y1 = r.rect
        if x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
            return r.name
    return None


class SafeZone:
    """Validator titik untuk satu base: di dalam layar (margin) dan di luar mask HUD."""

    def __init__(self, base: BaseAnalysis, army: list[ArmySlot]) -> None:
        self.base = base
        self.rects = hud_rects(base.screen_size)
        # Dalam layar (margin SPREAD_SCREEN_MARGIN_REF); bar army sudah jadi rect mask "army_bar".
        w, h = base.screen_size
        m = config.SPREAD_SCREEN_MARGIN_REF * h / config.REFERENCE_HEIGHT
        self.box = (m, m, w - 1 - m, h - 1 - m)
        s = base.screen_size[1] / config.REFERENCE_HEIGHT
        self.step = max(1.0, config.HUD_SHIFT_STEP_REF * s)
        self.min_gap = config.HUD_MIN_GAP_REF * s
        self.reach = math.hypot(*base.screen_size)

    def valid(self, p: tuple[float, float]) -> bool:
        x0, y0, x1, y1 = self.box
        return x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and hud_hit(p, self.rects) is None

    def masked(self, p: Point) -> bool:
        return not self.valid(p)

    # ---------- spell / titik tunggal tanpa garis ----------

    def nearest_valid(self, p: Point, others: list[Point] = (), gap: float = 0.0) -> Point | None:
        """Titik valid terdekat 2D (cincin konsentris), berjarak >= gap dari `others`."""
        if self.valid(p) and _far(p, others, gap):
            return p
        def ok(q: Point) -> bool:
            return self.valid(q) and _far(q, others, gap)

        r = self.step
        while r <= self.reach:
            n = 8 * max(1, math.ceil(2 * math.pi * r / self.step / 8))  # kelipatan 8: arah sumbu ikut
            found: list[Point] = []
            for k in range(n):
                a = 2 * math.pi * k / n
                ux, uy = math.cos(a), math.sin(a)
                if not ok((round(p[0] + r * ux), round(p[1] + r * uy))):
                    continue
                lo, hi = max(0.0, r - self.step), r  # rapatkan ke p (biseksi per arah)
                for _ in range(8):
                    mid = (lo + hi) / 2
                    if ok((round(p[0] + mid * ux), round(p[1] + mid * uy))):
                        hi = mid
                    else:
                        lo = mid
                found.append((round(p[0] + hi * ux), round(p[1] + hi * uy)))
            if found:
                return min(found, key=lambda q: (_d(q, p), q))
            r += self.step
        return None

    def safe_point(self, p: Point, what: str = "") -> Point:
        if self.valid(p):
            return p
        q = self.nearest_valid(p)
        if q is None:
            log.warning("HUD mask: tidak ada titik valid untuk %s %s, dipakai apa adanya", what, p)
            return p
        log.info("HUD mask: %s %s (%s) -> %s", what, p, hud_hit(p, self.rects) or "luar layar", q)
        return q

    # ---------- grup titik di satu garis sisi ----------

    def side_direction(self, side: Side, pts: list[Point]) -> tuple[float, float]:
        """Arah satuan garis sisi (dx >= 0): dari titik grup kalau >= 2 titik berbeda,
        lalu dari spawn point sisi itu, terakhir dari edge_slope."""
        cands = [pts, [sp.pos for sp in side_spawns_sorted(self.base.spawn_points, side)]]
        for c in cands:
            c = sorted(set(c))
            if len(c) >= 2:
                dx, dy = c[-1][0] - c[0][0], c[-1][1] - c[0][1]
                if dx > 0 and (dy == 0 or (dy > 0) == (_EDGE_SIGN[side] > 0)):
                    return _unit(dx, dy)
        return _unit(1.0, edge_slope(side, self.base.spawn_points))

    def slide(self, p: Point, d: tuple[float, float], others: list[Point], gap: float) -> Point | None:
        """Titik valid terdekat dari p sepanjang garis p + t*d, berjarak >= gap dari `others`."""
        k = 1
        while k * self.step <= self.reach:
            t = k * self.step
            for sgn in (1, -1):
                q = (round(p[0] + sgn * t * d[0]), round(p[1] + sgn * t * d[1]))
                if self.valid(q) and _far(q, others, gap):
                    return q
            k += 1
        return None

    def safe_group(self, points: list[Point], side: Side, what: str = "") -> list[Point]:
        """Geser titik grup sebar satu sisi yang jatuh di mask, sepanjang garis sisi."""
        if all(self.valid(p) for p in points):
            return list(points)
        d = self.side_direction(side, points)
        out: list[Point | None] = [p if self.valid(p) else None for p in points]
        for i, p in enumerate(points):
            if out[i] is not None:
                continue
            others = [q for q in out if q is not None]
            q = self.slide(p, d, others, self.min_gap)
            if q is None:  # rapatkan
                q = self.slide(p, d, others, 0.0)
            if q is None:
                q = self.nearest_valid(p, others, self.min_gap) or self.nearest_valid(p)
                log.warning("HUD mask: garis sisi %s tidak punya titik valid untuk %s %s, pakai titik "
                            "valid terdekat %s", side.value, what, p, q)
                if q is None:
                    q = p
            else:
                log.info("HUD mask: %s sisi %s %s (%s) -> %s", what, side.value, p,
                         hud_hit(p, self.rects) or "luar layar", q)
            out[i] = q
        # tetap berjejer: urutan titik sepanjang garis sama seperti sebelum digeser
        res = [q for q in out if q is not None]
        proj = lambda p: p[0] * d[0] + p[1] * d[1]  # noqa: E731
        order = sorted(range(len(points)), key=lambda i: proj(points[i]))
        for i, q in zip(order, sorted(res, key=proj)):
            out[i] = q
        return [q for q in out if q is not None]

    def safe_pairs(self, pairs: list[tuple[SpawnPoint, int]], what: str = "") -> list[tuple[SpawnPoint, int]]:
        """safe_group untuk hasil spread_targets/spread_deploy (per sisi), urutan tetap."""
        out = list(pairs)
        for side in dict.fromkeys(sp.side for sp, _ in pairs):
            idx = [i for i, (sp, _) in enumerate(pairs) if sp.side == side]
            fixed = self.safe_group([pairs[i][0].pos for i in idx], side, what)
            for i, q in zip(idx, fixed):
                sp, n = pairs[i]
                if q != sp.pos:
                    out[i] = (SpawnPoint(-1, q, side), n)
        return out


def _d(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _far(p: Point, others: list[Point], gap: float) -> bool:
    return gap <= 0 or all(_d(p, o) >= gap for o in others)


def _unit(dx: float, dy: float) -> tuple[float, float]:
    n = math.hypot(dx, dy)
    return (dx / n, dy / n)
