"""Strategy Builder Base (Desa Tukang): LLM + fallback rule-based offline.

Beda dengan Home Village:
- Tidak ada spell / clan castle / siege: hanya deploy troop & hero.
- Active ability troop (Boxer Giant, Bomber, Baby Dragon, Cannon Cart, Night Witch, Drop
  Ship, Power PEKKA, Electrofire Wizard) dijadwalkan sebagai `Action(type="hero_ability")`:
  executor men-tap `slot.slot_pos`, yang di game memicu ability troop maupun hero.
- Hero BB (Battle Machine / Battle Copter) punya ability charge yang terisi ulang: dipakai
  sampai `BB_HERO_MAX_ABILITY_USES_PER_STAGE` kali per stage.
- Battle 2 stage (BH6+). Stage 2 memakai army survivor + reinforcement yang dibaca ulang.

Pro-player (T52):
- Deploy tiap unit diserialisasi (`serialize_bursts`): sebaran satu unit selesai dulu sebelum
  kartu unit berikut di-tap (tanpa bolak-balik kartu), untuk plan LLM maupun rule-based.
- Troop ability otomatis untuk troop katalog ber-active-ability dan camp `unknown_troop_*`
  berisi 1 unit, kalau LLM lupa menjadwalkannya.
- Sisi dipilih anti-Crusher/Roaster (ground) atau anti-Air Bombs/Firecrackers (udara), dekat
  Builder Hall; DPS bisa diapit ke sisi tetangga (funnel 2 sisi). Baby Dragon disebar lebar
  (Tantrum), Sneaky Archer 2 gelombang (Cloak), Cannon Cart di belakang tank.
- `BBStrategy(memory=...)`: `recall_for_prompt("builder", ...)` disisipkan ke prompt LLM.

Pro micro (T56):
- Ability troop baru dipicu setelah SEMUA deploy selesai (>= deploy terakhir + 800 ms) dan
  setelah unit berjalan masuk jangkauan (boxer_giant +4000 ms, baby_dragon +4200 ms); ability
  hero digeser keluar dari jendela burst deploy: tidak ada tap ability di tengah sebaran.
- Cannon Cart = TOGGLE Mortar<->Wheels: siklus Wheels->Mortar->Wheels->Mortar->Wheels (4 tap,
  fast_deploy 2 tap), selalu berakhir mobile di Wheels. Toggle tunggal dari LLM dinormalisasi.
- Push sinergis: tank + hero + cannon_cart + sneaky_archer di sisi ground (dekat Builder Hall,
  jauh dari Crusher/Roaster; Sneaky di tepi luar sisi itu sebagai funnel), unit udara
  (baby_dragon dll.) di sisi flank udara (utamakan tetangga, jauhi Air Bombs/Firecrackers).

Semua titik deploy lolos safe-zone HUD (`strategy.hud.SafeZone`). Plan selalu diakhiri
tepat satu `Action("end")`: executor berhenti mengirim aksi, BUKAN menekan Akhiri Serangan.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, replace
from typing import Any, Callable

from core.contracts import Action, ArmySlot, BaseAnalysis, BattlePlan, Point, ScreenProfile, Side, SpawnPoint
from strategy.geometry import (SIDE_ABBR, centroid, core_target, line_points, parse_side,
                               side_spawns_sorted, spread_deploy, spread_window, usable_spawn_points)
from strategy.hud import SafeZone
from strategy.llm import LLMCall, LLMResponse, make_openai_llm
from strategy.parse import ParsedPlan, PlanError, extract_json

from . import config
from .catalog import (ability_delay_ms, bb_deploy_wave, has_active_ability, is_air_army,
                      is_unknown_troop, lookup_bb_building, lookup_bb_unit)
from .contracts import BBBattleContext, BBStage

log = logging.getLogger(__name__)

BB_DEPLOY_KINDS: frozenset[str] = frozenset({"troop", "hero"})
BB_ACTION_TYPES = ("deploy", "hero_ability", "wait")
HERO_ABILITY_NOTE = "hero ability"

_ACTION_ORDER: dict[str, int] = {"deploy": 0, "wait": 1, "hero_ability": 2}

# ---------- Konstanta pro micro T56 (sengaja di sini, bukan config.py) ----------
BB_MICRO_ABILITY_DELAY_MS: dict[str, int] = {"boxer_giant": 4000, "baby_dragon": 4200}
BB_MICRO_AFTER_LAST_DEPLOY_MS = 800      # ability troop >= deploy terakhir + ini
BB_CC_FIRST_MORTAR_DELAY_MS = 4500       # Wheels -> Mortar pertama setelah deploy Cannon Cart
BB_CC_AFTER_LAST_DEPLOY_MS = 1200
BB_CC_MORTAR_HOLD_MS = 9000              # lama Mortar Mode sebelum kembali ke Wheels
BB_CC_WHEELS_ROLL_MS = 6000              # lama maju di Wheels sebelum Mortar berikutnya
BB_CC_TOGGLES = 14                       # genap (7 siklus ~106 dtk): selalu berakhir di Wheels
BB_CC_FAST_TOGGLES = 2
BB_AIR_FLANK_NONADJ_PENALTY = 2.0        # flank udara: sisi tidak bertetangga dengan ground
BB_AIR_FLANK_SAME_SIDE_PENALTY = 1.0     # flank udara = sisi ground (boleh, tapi kurang disukai)
BB_BABY_DRAGON_CAMP_GAP_REF = 250        # jarak min antar-camp baby_dragon satu sisi (px referensi)
_CLOSED_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)


def _strip_think(text: str) -> str:
    """Buang blok `<think>...</think>` maupun `<think>` tak tertutup akibat `max_tokens`."""
    cleaned = _CLOSED_THINK_RE.sub("", text)
    return _UNCLOSED_THINK_RE.sub("", cleaned)


# ---------- Helper ----------

def _ready(army: list[ArmySlot]) -> list[ArmySlot]:
    return [s for s in army if s.ready and s.count > 0 and s.kind in BB_DEPLOY_KINDS]


def _deploy_note(unit: str, side: Side, cum: int | None = None, total: int | None = None) -> str:
    base = f"{unit} sisi {SIDE_ABBR[side]}"
    return base if cum is None else f"{base} {cum}/{total}"


def _troop_ability_note(unit: str) -> str:
    info = lookup_bb_unit(unit)
    return f"ability {info.ability_name}" if info and info.ability_name else f"ability {unit}"


def _hero_ability_note(k: int, uses: int) -> str:
    return HERO_ABILITY_NOTE if uses <= 1 else f"{HERO_ABILITY_NOTE} {k}/{uses}"


def _unit_name(unit: str | None) -> str | None:
    info = lookup_bb_unit(unit)
    return info.name if info is not None else None


def bb_spread_targets(ordered: list[SpawnPoint], count: int, base: BaseAnalysis, army: list[ArmySlot],
                      anchor: SpawnPoint | None = None, unit: str | None = None) -> list[tuple[SpawnPoint, int]]:
    """Sebar `count` ke min(BB_SPREAD_MAX_POINTS, count) titik di satu sisi.

    Default: jendela spawn bersebelahan; spawn kurang -> titik sintetis di garis sisi.
    `baby_dragon`: titik berjarak sama sepanjang SELURUH sisi (Tantrum: naga saling jauh).
    """
    if not ordered:
        return []
    k = max(1, min(config.BB_SPREAD_MAX_POINTS, count))
    side = ordered[0].side
    if k > 1 and _unit_name(unit) == "baby_dragon":
        if len(ordered) >= 2 * k:
            picks = [ordered[round(i * (len(ordered) - 1) / (k - 1))] for i in range(k)]
            return spread_deploy(picks, count)
        return spread_deploy([SpawnPoint(-1, p, side) for p in line_points(ordered, k, base, army)], count)
    if len(ordered) >= k:
        return spread_deploy(spread_window(ordered, count, anchor, max_points=config.BB_SPREAD_MAX_POINTS), count)
    return spread_deploy([SpawnPoint(-1, p, side) for p in line_points(ordered, k, base, army)], count)


def bb_camp_gap_px(base: BaseAnalysis) -> float:
    """Jarak minimum antar-camp baby_dragon (Tantrum) di layar ini: 250 * profile.scale."""
    return BB_BABY_DRAGON_CAMP_GAP_REF * ScreenProfile(base.screen_size).scale


def bb_split_camp_points(ordered: list[SpawnPoint], camps: list[tuple[str, int]], base: BaseAnalysis,
                         army: list[ArmySlot]) -> list[list[tuple[SpawnPoint, int]]]:
    """Sebar >= 2 camp (unit, count) di SATU sisi dari ujung ke ujung, satu segmen per camp.

    Dipakai untuk camp `baby_dragon`, `baby_dragon_2`, ...: tiap camp count=1 dulu jatuh di
    titik tengah sisi yang SAMA (Tantrum mati, 1 splash Air Bombs membunuh semua). Sekarang
    jangkar camp ke-i = indeks merata sepanjang `ordered` (ujung ke ujung, titik berbeda selama
    len(ordered) >= jumlah camp); count > 1 disebar di dalam segmen camp itu. Spawn kurang ->
    titik sintetis berbeda di garis sisi (`line_points`).
    """
    n = len(camps)
    if not ordered or n == 0:
        return [[] for _ in camps]
    if n == 1:
        unit, count = camps[0]
        return [bb_spread_targets(ordered, count, base, army, unit=unit)]
    side, length = ordered[0].side, len(ordered)
    if length < n:
        pts = line_points(ordered, n, base, army)
        if len(pts) < n:
            pts = (pts * n)[:n] if pts else [ordered[0].pos] * n
        return [[(SpawnPoint(-1, pts[i], side), count)] for i, (_, count) in enumerate(camps)]
    idx = [round(i * (length - 1) / (n - 1)) for i in range(n)]
    bounds = [0] + [(idx[i] + idx[i + 1] + 1) // 2 for i in range(n - 1)] + [length]
    out: list[list[tuple[SpawnPoint, int]]] = []
    for i, (unit, count) in enumerate(camps):
        if count <= 1:
            out.append([(ordered[idx[i]], max(1, count))])
            continue
        seg = ordered[bounds[i]:bounds[i + 1]] or [ordered[idx[i]]]
        out.append(bb_spread_targets(seg, count, base, army, unit=unit))
    gap = bb_camp_gap_px(base)
    anchors = [ordered[j].pos for j in idx]
    if min(math.dist(a, b) for a, b in zip(anchors, anchors[1:])) < gap:
        log.info("baby_dragon: sisi %s terlalu pendek untuk jarak %.0f px antar-camp, dipakai ujung ke ujung",
                 SIDE_ABBR[side], gap)
    return out


def _is_baby_dragon(unit: str | None) -> bool:
    return _unit_name(unit) == "baby_dragon"


# ---------- Pemilihan sisi ----------

_ADJACENT: dict[Side, tuple[Side, Side]] = {
    Side.TOP_LEFT: (Side.TOP_RIGHT, Side.BOTTOM_LEFT),
    Side.TOP_RIGHT: (Side.TOP_LEFT, Side.BOTTOM_RIGHT),
    Side.BOTTOM_LEFT: (Side.TOP_LEFT, Side.BOTTOM_RIGHT),
    Side.BOTTOM_RIGHT: (Side.TOP_RIGHT, Side.BOTTOM_LEFT),
}


def _side_centers(spawns: list[SpawnPoint]) -> dict[Side, Point]:
    centers: dict[Side, Point] = {}
    for side in Side:
        c = centroid(sp.pos for sp in spawns if sp.side == side)
        if c is not None:
            centers[side] = c
    return centers


def _side_threats(base: BaseAnalysis, spawns: list[SpawnPoint], air: bool) -> dict[Side, int]:
    centers = _side_centers(spawns)
    threats = {side: 0 for side in centers}
    if not centers:
        return threats
    for d in base.defenses:
        info = lookup_bb_building(d.label)
        if info is None:
            continue
        threat = info.threat_air if air else info.threat_ground
        if threat <= 0:
            continue
        p = d.bbox.center
        nearest = min(centers, key=lambda s: (math.dist(p, centers[s]), list(Side).index(s)))
        threats[nearest] += threat
    return threats


def bb_side_threats(base: BaseAnalysis, army: list[ArmySlot], spawns: list[SpawnPoint]) -> dict[Side, int]:
    """Skor ancaman per sisi (yang punya spawn) untuk komposisi army sekarang.

    Tiap defense BB yang dikenali katalog menyumbang threat_air (army dominan udara) atau
    threat_ground ke sisi yang centroid spawn-nya paling dekat.
    """
    return _side_threats(base, spawns, is_air_army(army))


def pick_bb_side(base: BaseAnalysis, army: list[ArmySlot], spawns: list[SpawnPoint] | None = None) -> Side | None:
    """weak_side (kalau punya spawn) -> sisi ancaman terkecil untuk army ini -> spawn terbanyak."""
    spawns = usable_spawn_points(base, army) if spawns is None else spawns
    if not spawns:
        return None
    if base.weak_side is not None and any(sp.side == base.weak_side for sp in spawns):
        return base.weak_side
    counts = Counter(sp.side for sp in spawns)
    threats = bb_side_threats(base, army, spawns)
    order = list(Side)
    return min(counts, key=lambda s: (threats.get(s, 0), -counts[s], order.index(s)))


def _core_point(base: BaseAnalysis) -> Point | None:
    if base.town_hall is not None:
        return base.town_hall.bbox.center
    return core_target(base)


def bb_score_sides(base: BaseAnalysis, spawns: list[SpawnPoint], air: bool) -> dict[Side, float]:
    """Skor pro per sisi (makin KECIL makin bagus).

    threat katalog (dominan) + kedekatan defense kunci (ground: Crusher/Roaster; udara:
    Air Bombs/Firecrackers) + jarak sisi ke Builder Hall (atau core_center).
    """
    centers = _side_centers(spawns)
    threats = _side_threats(base, spawns, air)
    ref = float(max(1, base.screen_size[1]))
    avoid = config.BB_PRO_AVOID_AIR if air else config.BB_PRO_AVOID_GROUND
    core = _core_point(base)
    scores: dict[Side, float] = {}
    for side, c in centers.items():
        sc = config.BB_PRO_THREAT_WEIGHT * threats.get(side, 0)
        for d in base.defenses:
            info = lookup_bb_building(d.label)
            w = avoid.get(info.name, 0.0) if info is not None else 0.0
            if w:
                sc += config.BB_PRO_AVOID_WEIGHT * w * max(0.0, 1.0 - math.dist(d.bbox.center, c) / ref)
        if core is not None:
            sc += config.BB_PRO_CORE_WEIGHT * math.dist(core, c) / ref
        scores[side] = sc
    return scores


def pick_pro_side(base: BaseAnalysis, spawns: list[SpawnPoint], air: bool) -> Side | None:
    """weak_side (kalau punya spawn) -> skor pro terkecil -> spawn terbanyak -> urutan Side."""
    if not spawns:
        return None
    if base.weak_side is not None and any(sp.side == base.weak_side for sp in spawns):
        return base.weak_side
    counts = Counter(sp.side for sp in spawns)
    scores = bb_score_sides(base, spawns, air)
    order = list(Side)
    return min(counts, key=lambda s: (round(scores.get(s, 0.0), 6), -counts[s], order.index(s)))


def pick_flank_side(base: BaseAnalysis, spawns: list[SpawnPoint], primary: Side, air: bool) -> Side | None:
    """Sisi tetangga `primary` untuk DPS funnel; None kalau tetangga lebih berbahaya dari primary."""
    scores = bb_score_sides(base, spawns, air)
    threats = _side_threats(base, spawns, air)
    cands = [s for s in _ADJACENT[primary] if s in scores]
    if not cands:
        return None
    order = list(Side)
    best = min(cands, key=lambda s: (round(scores[s], 6), order.index(s)))
    return best if threats.get(best, 0) <= threats.get(primary, 0) else None


def pick_air_flank_side(base: BaseAnalysis, spawns: list[SpawnPoint], ground: Side) -> Side:
    """Sisi flank unit udara: skor udara (anti Air Bombs/Firecrackers, dekat BH) terkecil,
    utamakan tetangga sisi ground (tank menarik aggro) dibanding sisi seberang / sisi sama."""
    scores = bb_score_sides(base, spawns, air=True)
    if not scores:
        return ground
    order = list(Side)

    def key(side: Side) -> tuple[float, int]:
        pen = 0.0 if side in _ADJACENT[ground] else (
            BB_AIR_FLANK_SAME_SIDE_PENALTY if side == ground else BB_AIR_FLANK_NONADJ_PENALTY)
        return (round(scores[side] + pen, 6), order.index(side))

    return min(scores, key=key)


def _is_air_unit(name: str) -> bool:
    info = lookup_bb_unit(name)
    return info is not None and info.movement == "air"


# ---------- Burst deploy (anti-interleave) ----------

@dataclass
class _Burst:
    """Satu ledakan tap untuk SATU unit; tap ke-j pada start + j * BB_SPREAD_STEP_MS."""

    unit: str
    req: int
    order: tuple[int, ...]
    taps: list[tuple[Point, int, str]]
    after: int | None = None        # indeks burst yang wajib selesai dulu (gelombang Sneaky)
    after_gap: int = 0
    lead: bool = False              # tank: menang tie-break pada req sama
    trail_tank: bool = False        # cannon_cart: >= akhir tank + BB_CANNON_CART_TRAIL_MS
    start: int = -1
    end: int = -1

    @property
    def scheduled(self) -> bool:
        return self.start >= 0


def _is_tank(unit: str) -> bool:
    info = lookup_bb_unit(unit)
    return info is not None and info.kind == "troop" and info.role == "tank"


def _unit_bursts(unit: str, req: int, order: tuple[int, ...], taps: list[tuple[Point, int, str]],
                 fast: bool, first_index: int) -> list[_Burst]:
    """Burst untuk satu deploy; sneaky_archer count besar dipecah 2 gelombang (Cloak)."""
    name = _unit_name(unit)
    lead, trail = _is_tank(unit), name == "cannon_cart"
    total = sum(n for _, n, _ in taps)
    if (name == "sneaky_archer" and not fast and total >= config.BB_SNEAKY_STAGGER_MIN_COUNT
            and len(taps) >= 2):
        half = len(taps) // 2
        return [
            _Burst(unit, req, order + (0,), taps[:half], lead=lead, trail_tank=trail),
            _Burst(unit, req, order + (1,), taps[half:], after=first_index,
                   after_gap=config.BB_SNEAKY_WAVE_GAP_MS, lead=lead, trail_tank=trail),
        ]
    return [_Burst(unit, req, order + (0,), taps, lead=lead, trail_tank=trail)]


def serialize_bursts(bursts: list[_Burst], fast: bool = False) -> list[_Burst]:
    """Jadwalkan burst berurutan: burst unit berikut mulai >= akhir burst sebelumnya + jeda.

    Urutan = req terkecil (tie: tank dulu, lalu urutan asal). Gelombang dependen (`after`)
    baru boleh mulai setelah burst induknya selesai + `after_gap`.
    """
    switch = config.BB_FAST_UNIT_SWITCH_GAP_MS if fast else config.BB_UNIT_SWITCH_GAP_MS
    step = config.BB_SPREAD_STEP_MS
    pending = set(range(len(bursts)))
    prev_end: int | None = None
    prev_unit: str | None = None
    tank_end: int | None = None
    while pending:
        cands = []
        for i in pending:
            b = bursts[i]
            req = b.req
            if b.after is not None:
                dep = bursts[b.after]
                if not dep.scheduled:
                    continue
                req = max(req, dep.end + b.after_gap)
            if b.trail_tank and tank_end is not None:
                req = max(req, tank_end + config.BB_CANNON_CART_TRAIL_MS)
            cands.append((req, 0 if b.lead else 1, b.order, i))
        req, _, _, i = min(cands)
        b = bursts[i]
        if prev_end is not None:
            req = max(req, prev_end + (switch if b.unit != prev_unit else step))
        b.start = req
        b.end = req + (len(b.taps) - 1) * step
        prev_end, prev_unit = b.end, b.unit
        if _is_tank(b.unit):
            tank_end = b.end if tank_end is None else max(tank_end, b.end)
        pending.discard(i)
    return bursts


def _burst_actions(bursts: list[_Burst]) -> list[tuple[int, int, tuple[int, ...], Action]]:
    out = []
    for b in bursts:
        for j, (pos, n, note) in enumerate(b.taps):
            t = b.start + j * config.BB_SPREAD_STEP_MS
            out.append((t, _ACTION_ORDER["deploy"], b.order + (j,), Action(t, "deploy", b.unit, pos, n, note)))
    return out


def _taps(unit: str, pts: list[tuple[SpawnPoint, int]], single: bool) -> list[tuple[Point, int, str]]:
    total, cum, out = sum(n for _, n in pts), 0, []
    for sp, n in pts:
        cum += n
        note = _deploy_note(unit, sp.side) if single else _deploy_note(unit, sp.side, cum, total)
        out.append((sp.pos, n, note))
    return out


def auto_troop_ability(slot: ArmySlot) -> bool:
    """Troop yang abilitynya dipicu re-tap slot: katalog active ability, atau camp ungu
    `unknown_troop_*` berisi 1 unit (BB 2.0: Boxer Giant/Cannon Cart/PEKKA/...) / ability_ready."""
    if slot.kind != "troop":
        return False
    if lookup_bb_unit(slot.name) is not None:
        return has_active_ability(slot.name)
    return is_unknown_troop(slot.name) and (slot.count == 1 or getattr(slot, "ability_ready", None) is True)


def _shift_out_of_bursts(t: int, bursts: list[_Burst]) -> int:
    """Geser t keluar dari jendela burst deploy [start, end) mana pun (tanpa interleave).

    t == end aman: pada t sama deploy selalu diurutkan sebelum ability."""
    moved = True
    while moved:
        moved = False
        for b in bursts:
            if b.scheduled and b.start <= t < b.end:
                t, moved = b.end + config.BB_SPREAD_STEP_MS, True
    return t


def _troop_ability_delay(unit: str) -> int:
    name = _unit_name(unit)
    if name in BB_MICRO_ABILITY_DELAY_MS:
        return BB_MICRO_ABILITY_DELAY_MS[name]
    return ability_delay_ms(unit) if lookup_bb_unit(unit) else config.BB_TROOP_ABILITY_DEFAULT_DELAY_MS


def cannon_cart_toggle_times(first_t: int, deploy_end: int, last_deploy: int, fast: bool) -> list[int]:
    """Siklus Wheels->Mortar->Wheels(->Mortar->Wheels): jumlah tap selalu genap, berakhir Wheels.

    Pasangan yang melewati BB_MAX_T_MS dibuang utuh (tidak pernah berhenti di Mortar).
    """
    t = max(first_t, deploy_end + BB_CC_FIRST_MORTAR_DELAY_MS, last_deploy + BB_CC_AFTER_LAST_DEPLOY_MS)
    times: list[int] = []
    for k in range(BB_CC_FAST_TOGGLES if fast else BB_CC_TOGGLES):
        if k:
            t += BB_CC_MORTAR_HOLD_MS if k % 2 else BB_CC_WHEELS_ROLL_MS
        times.append(t)
    while times and times[-1] > config.BB_MAX_T_MS:
        times = times[:-2]
    return times


def _schedule_abilities(bursts: list[_Burst], slots: dict[str, ArmySlot], fast: bool,
                        llm_abilities: list[tuple[int, tuple[int, ...], str]] | None
                        ) -> list[tuple[int, int, tuple[int, ...], Action]]:
    """Ability setelah deploy selesai (posisi burst final), tanpa interleave dengan deploy.

    llm_abilities None (rule-based): hero 3x (fast 1x) dari deploy hero. Dari LLM: digeser
    ke >= akhir deploy unit itu dan jarak recharge hero dijaga. Troop ber-ability yang belum
    punya ability otomatis dapat 1x. Ability troop >= max(akhir deploy unit + delay pro,
    deploy terakhir + BB_MICRO_AFTER_LAST_DEPLOY_MS); ability hero digeser keluar burst.
    Cannon Cart dinormalisasi ke siklus toggle genap (`cannon_cart_toggle_times`).
    Semua dijepit <= BB_MAX_T_MS.
    """
    deploy_start: dict[str, int] = {}
    deploy_end: dict[str, int] = {}
    for b in bursts:
        deploy_start[b.unit] = min(deploy_start.get(b.unit, b.start), b.start)
        deploy_end[b.unit] = max(deploy_end.get(b.unit, b.end), b.end)
    last_deploy = max(deploy_end.values()) if deploy_end else 0
    prio = _ACTION_ORDER["hero_ability"]
    out: list[tuple[int, int, tuple[int, ...], Action]] = []
    has_ability: set[str] = set()
    cc_first: dict[str, tuple[int, tuple[int, ...]]] = {}

    def troop_t(unit: str, t: int) -> int:
        return max(t, deploy_end[unit] + _troop_ability_delay(unit), last_deploy + BB_MICRO_AFTER_LAST_DEPLOY_MS)

    def hero_times(unit: str, raw: list[int]) -> list[int]:
        kept: list[int] = []
        for t in sorted(raw):
            t = max(t, deploy_end[unit])
            if kept:
                t = max(t, kept[-1] + config.BB_HERO_ABILITY_RECHARGE_MS)
            t = _shift_out_of_bursts(t, bursts)
            if t > config.BB_MAX_T_MS:
                log.warning("ability %s digeser melewati BB_MAX_T_MS, dibuang", unit)
                continue
            kept.append(t)
        return kept

    if llm_abilities is None:
        for h, (unit, slot) in enumerate(slots.items()):
            if slot.kind == "hero" and unit in deploy_start:
                kept = hero_times(unit, _hero_ability_times(deploy_start[unit], fast))
                for k, ta in enumerate(kept, 1):
                    out.append((ta, prio, (10_000, h, k), Action(ta, "hero_ability", unit,
                                                              note=_hero_ability_note(k, len(kept)))))
                has_ability.add(unit)
    else:
        hero_raw: dict[str, list[tuple[int, tuple[int, ...]]]] = {}
        for t, order, unit in sorted(llm_abilities):
            if unit not in deploy_end:
                continue
            if slots[unit].kind == "hero":
                hero_raw.setdefault(unit, []).append((t, order))
                continue
            has_ability.add(unit)
            if _unit_name(unit) == "cannon_cart":
                cc_first.setdefault(unit, (t, order))
                continue
            if unit in {a.unit for *_, a in out}:
                continue  # troop ability non-toggle: 1x
            t = troop_t(unit, t)
            if t > config.BB_MAX_T_MS:
                log.warning("ability %s digeser melewati BB_MAX_T_MS, dibuang", unit)
                continue
            out.append((t, prio, order, Action(t, "hero_ability", unit, note=_troop_ability_note(unit))))
        for unit, items in hero_raw.items():
            kept = hero_times(unit, [t for t, _ in items])
            base_order = items[-1][1] if items else (10_000,)
            if not fast and kept:
                while len(kept) < config.BB_HERO_MAX_ABILITY_USES_PER_STAGE:
                    nxt = _shift_out_of_bursts(kept[-1] + config.BB_HERO_ABILITY_RECHARGE_MS, bursts)
                    if nxt > config.BB_MAX_T_MS:
                        break
                    kept.append(nxt)
            for k, ta in enumerate(kept):
                order = items[k][1] if k < len(items) else base_order + (k,)
                out.append((ta, prio, order, Action(ta, "hero_ability", unit, note=HERO_ABILITY_NOTE)))
            has_ability.add(unit)
        # Hero yang di-deploy LLM tapi belum diberi ability tetap dapat siklus recharge penuh.
        for h, (unit, slot) in enumerate(slots.items()):
            if slot.kind == "hero" and unit in deploy_start and unit not in has_ability:
                kept = hero_times(unit, _hero_ability_times(deploy_start[unit], fast))
                for k, ta in enumerate(kept, 1):
                    out.append((ta, prio, (10_000, h, k), Action(ta, "hero_ability", unit,
                                                              note=_hero_ability_note(k, len(kept)))))
                has_ability.add(unit)
    for n, (unit, end) in enumerate(sorted(deploy_end.items(), key=lambda x: (x[1], x[0]))):
        slot = slots.get(unit)
        if slot is None or unit in has_ability or not auto_troop_ability(slot):
            continue
        if _unit_name(unit) == "cannon_cart":
            cc_first[unit] = (0, (20_000, n))
            continue
        ta = troop_t(unit, end + 1)
        if ta > config.BB_MAX_T_MS:
            continue
        out.append((ta, prio, (20_000, n), Action(ta, "hero_ability", unit, note=_troop_ability_note(unit))))
    for unit, (first, order) in cc_first.items():
        times = cannon_cart_toggle_times(first, deploy_end[unit], last_deploy, fast)
        for k, ta in enumerate(times):
            mode = "Mortar" if k % 2 == 0 else "Wheels"
            out.append((ta, prio, order + (k,), Action(ta, "hero_ability", unit,
                                                      note=f"Cannon Cart {mode} {k + 1}/{len(times)}")))
    return out


# ---------- Rule-based ----------

def _hero_ability_times(t_deploy: int, fast: bool) -> list[int]:
    uses = 1 if fast else config.BB_HERO_MAX_ABILITY_USES_PER_STAGE
    return [t_deploy + config.BB_HERO_FIRST_ABILITY_DELAY_MS + k * config.BB_HERO_ABILITY_RECHARGE_MS
            for k in range(uses)]


def _rule_sort_key(item: tuple[int, ArmySlot]) -> tuple[int, int, int]:
    i, slot = item
    return (bb_deploy_wave(slot.name), 0 if _is_tank(slot.name) else 1, i)


def _sneaky_edge_points(ordered: list[SpawnPoint], count: int) -> list[tuple[SpawnPoint, int]] | None:
    """Sneaky Archer di TEPI LUAR sisi push (funnel): separuh titik di ujung kiri, separuh di
    ujung kanan sisi itu, sehingga hero & tank tergiring masuk ke core. None = spawn kurang."""
    k = max(1, min(config.BB_SPREAD_MAX_POINTS, count))
    if k < 2 or len(ordered) < k:
        return None
    half = k // 2
    pts = ordered[:half] + ordered[len(ordered) - (k - half):]
    return spread_deploy(pts, count)


def bb_push_sides(base: BaseAnalysis, army: list[ArmySlot], spawns: list[SpawnPoint]
                  ) -> tuple[Side | None, Side | None]:
    """(sisi push ground, sisi flank udara) pro T56.

    Ada unit ground (tank/hero/cannon_cart/sneaky_archer/...) -> sisi ground = skor ground
    (dekat Builder Hall, jauh Crusher/Roaster); unit udara -> `pick_air_flank_side`. Army
    tanpa unit ground: semua di sisi skor udara. Flank None kalau tidak ada unit udara.
    """
    usable = _ready(army)
    ground = [s for s in usable if not _is_air_unit(s.name)]
    air = [s for s in usable if _is_air_unit(s.name)]
    if not ground:
        return pick_pro_side(base, spawns, True), None
    side = pick_pro_side(base, spawns, False)
    if side is None or not air:
        return side, None
    if len({sp.side for sp in spawns}) < 2:
        return side, side
    return side, pick_air_flank_side(base, spawns, side)


def bb_rule_based_plan(base: BaseAnalysis, army: list[ArmySlot], ctx: BBBattleContext | None = None,
                       reason: str = "", stage: BBStage | None = None) -> BattlePlan:
    """Timeline offline pro: wave 0 (tank memimpin) -> wave 1 (wall_breaker/hero) -> wave 2 (dps).

    Push sinergis (T56): tank + hero + cannon_cart + sneaky_archer (tepi luar) di sisi ground
    (anti-Crusher/Roaster, dekat Builder Hall); unit udara di flank udara (anti Air Bombs/
    Firecrackers, utamakan tetangga). Tiap unit disebar penuh sebelum unit berikut (tanpa
    interleave), lalu ability troop setelah semua deploy, toggle Cannon Cart genap, hero 3x.
    """
    ctx = ctx or BBBattleContext()
    if stage is not None:
        ctx = replace(ctx, stage=stage)
    prefix = f"BB stage {ctx.stage} " + (f"fallback rule-based ({reason})" if reason else "rule-based")
    spawns = usable_spawn_points(base, army)
    side, flank = bb_push_sides(base, army, spawns)
    if side is None:
        return BattlePlan([Action(0, "end")], reasoning=f"{prefix}: tidak ada spawn point yang bisa dipakai")
    if flank == side:
        flank = None

    ordered = side_spawns_sorted(spawns, side)
    mid = ordered[len(ordered) // 2].pos
    zone = SafeZone(base, army)
    skipped = [s.name for s in army if s.ready and s.count > 0 and s.kind not in BB_DEPLOY_KINDS]
    if skipped:
        log.warning("Builder Base tidak punya %s: slot dilewati", skipped)
    usable = _ready(army)
    seq = [s for _, s in sorted(enumerate(usable), key=_rule_sort_key)]
    step = config.BB_FAST_STEP_MS if ctx.fast_deploy else config.BB_RULE_STEP_MS
    flank_ordered = side_spawns_sorted(spawns, flank) if flank is not None else []

    def placement(slot: ArmySlot) -> tuple[bool, Side, list[SpawnPoint]]:
        on_flank = flank is not None and _is_air_unit(slot.name)
        return (on_flank, flank, flank_ordered) if on_flank else (on_flank, side, ordered)

    # Camp baby_dragon (baby_dragon, baby_dragon_2, ...) satu sisi: ujung ke ujung, bukan 1 titik.
    camp_pairs: dict[int, list[tuple[SpawnPoint, int]]] = {}
    by_side: dict[Side, list[int]] = {}
    for n, slot in enumerate(seq):
        if slot.kind != "hero" and _is_baby_dragon(slot.name):
            by_side.setdefault(placement(slot)[1], []).append(n)
    for camp_side, idxs in by_side.items():
        if len(idxs) >= 2:
            split = bb_split_camp_points(placement(seq[idxs[0]])[2],
                                         [(seq[n].name, seq[n].count) for n in idxs], base, army)
            camp_pairs.update(zip(idxs, split))

    bursts: list[_Burst] = []
    t = 0
    for n, slot in enumerate(seq):
        on_flank, unit_side, src = placement(slot)
        if slot.kind == "hero":
            pos = zone.safe_group([src[len(src) // 2].pos if on_flank else mid], unit_side, slot.name)[0]
            taps = [(pos, 1, _deploy_note(slot.name, unit_side))]
        else:
            pairs = camp_pairs.get(n)
            if pairs is None and _unit_name(slot.name) == "sneaky_archer" and not ctx.fast_deploy:
                pairs = _sneaky_edge_points(src, slot.count)
            if pairs is None:
                pairs = bb_spread_targets(src, slot.count, base, army, unit=slot.name)
            taps = _taps(slot.name, zone.safe_pairs(pairs, slot.name), False)
        new = _unit_bursts(slot.name, t, (n,), taps, ctx.fast_deploy, len(bursts))
        bursts.extend(new)
        t += (len(new[0].taps) - 1) * config.BB_SPREAD_STEP_MS + step
    serialize_bursts(bursts, ctx.fast_deploy)

    slots = {s.name: s for s in reversed(usable)}
    keyed = _burst_actions(bursts) + _schedule_abilities(bursts, slots, ctx.fast_deploy, None)
    actions = [a for *_, a in sorted(keyed, key=lambda x: x[:3])]
    end_t = max((a.t_ms for a in actions), default=0)
    actions.append(Action(end_t, "end"))
    where = side.value + (f", flank DPS udara {SIDE_ABBR[flank]}" if flank is not None else "")
    return BattlePlan(actions, reasoning=f"{prefix}: serang dari {where}")


# ---------- Prompt LLM ----------

_SYSTEM = """Perencana serangan Clash of Clans BUILDER BASE (Desa Tukang). Balas HANYA 1 objek JSON, tanpa markdown.
Input: stage=1|2 (stage 2 = survivor + reinforcement setelah stage 1), spawns=[id,side,x,y] (1 per sisi), def=[id,label,x,y], army=[unit,kind,count], ability=troop yang punya active ability, threat=skor bahaya per sisi untuk army ini.
Aturan:
- TIDAK ADA spell/clan castle di Builder Base: hanya type deploy, hero_ability, wait.
- unit HANYA dari army. Pakai SEMUA slot: total count per unit = army.
- deploy: "side" {sides}. Troop otomatis disebar; cukup 1 deploy per unit. Hero 1 titik.
- hero_ability: untuk hero (charge terisi ulang, maks {hero_uses}x per stage, jeda >= {recharge} ms) dan troop di "ability" (1x, >= 4 dtk setelah troop itu di-deploy DAN setelah SEMUA deploy selesai). Selalu SETELAH unit itu di-deploy.
- cannon_cart = TOGGLE Mortar<->Wheels: JANGAN tap 1x saja (macet diam di Mortar). Tiap tap Mortar dipasangkan tap balik Wheels ~9 dtk kemudian; akhiri di Wheels. Bot melengkapi siklusnya.
- t_ms naik, tanpa end. Maks {max_actions} action. Tanpa note. reasoning 1 kalimat pendek.
Format:
{example}
Tips pro:
- Sisi: utamakan weak, hindari threat tinggi. "pro" = sisi push ground (entry) & sisi flank udara (flank).
- Ground masuk dekat Builder Hall, jauhi Crusher/Roaster. Udara (baby_dragon/beta_minion/drop_ship) jauhi Air Bombs/Firecrackers.
- Tank dulu (boxer_giant memimpin), cannon_cart sedikit di belakang tank, lalu wall breaker/hero, lalu dps.
- Funnel 2 sisi: boxer_giant+battle_machine+cannon_cart+sneaky_archer push BARENG di entry (sneaky di tepi luar sisi itu), baby_dragon/udara flank lebar di sisi flank; jangan tumpuk semua unit di 1 titik.
- baby_dragon disebar lebar (Tantrum), sneaky_archer 2 gelombang (Cloak): bot mengatur titiknya.
- Unit berikut mulai SETELAH unit sebelumnya selesai disebar (~200 ms per titik); jangan tumpang tindih.
- Ability troop 1x >= 4 dtk setelah deploy & setelah semua deploy (jangan saat masih deploy); hero tiap recharge. Bot menambah ability troop yang lupa.
- Stage 2: army sedikit (survivor), jangan dibuang; habisi sisa bangunan."""


def _side_rep(spawns: list[SpawnPoint]) -> list[SpawnPoint]:
    out = []
    for side in Side:
        ordered = side_spawns_sorted(spawns, side)
        if ordered:
            out.append(ordered[len(ordered) // 2])
    return out


def build_bb_system_prompt(army: list[ArmySlot], spawns: list[SpawnPoint], memory_block: str = "") -> str:
    sides = [SIDE_ABBR[sp.side] for sp in _side_rep(spawns)] or ["TL", "TR", "BL", "BR"]
    ready = _ready(army)
    ex: list[dict[str, Any]] = [{"t_ms": 0, "type": "deploy", "unit": "a", "side": sides[0], "count": 4}]
    if any(s.kind == "hero" for s in ready):
        ex.append({"t_ms": 400, "type": "deploy", "unit": "h", "side": sides[0]})
        ex.append({"t_ms": 4400, "type": "hero_ability", "unit": "h"})
    example = json.dumps({"reasoning": "..", "actions": ex}, separators=(",", ":"))
    system = _SYSTEM.format(sides="|".join(sides), hero_uses=config.BB_HERO_MAX_ABILITY_USES_PER_STAGE,
                            recharge=config.BB_HERO_ABILITY_RECHARGE_MS, max_actions=config.BB_LLM_MAX_ACTIONS,
                            example=example)
    block = (memory_block or "").strip()[: config.BB_MEMORY_MAX_CHARS]
    return f"{system}\nMemori (serangan lalu & playbook pro):\n{block}" if block else system


def build_bb_payload(base: BaseAnalysis, army: list[ArmySlot], spawns: list[SpawnPoint],
                     ctx: BBBattleContext | None = None) -> dict:
    ctx = ctx or BBBattleContext()
    payload: dict[str, Any] = {"stage": ctx.stage}
    if ctx.bh_level is not None:
        payload["bh"] = ctx.bh_level
    if base.weak_side:
        payload["weak"] = SIDE_ABBR[base.weak_side]
    core = core_target(base)
    if core is not None:
        payload["core"] = list(core)
    if base.defenses:
        payload["def"] = [[f"D{i}", d.label, *d.bbox.center] for i, d in enumerate(base.defenses)]
    payload["spawns"] = [[sp.id, SIDE_ABBR[sp.side], *sp.pos] for sp in _side_rep(spawns)]
    ready = _ready(army)
    payload["army"] = [[s.name, s.kind, s.count] for s in ready]
    ability = [s.name for s in ready if auto_troop_ability(s)]
    if ability:
        payload["ability"] = ability
    threats = bb_side_threats(base, army, spawns)
    if any(threats.values()):
        payload["threat"] = {SIDE_ABBR[s]: v for s, v in threats.items()}
    air = is_air_army(army)
    if air:
        payload["air"] = 1
    entry, flank = bb_push_sides(base, army, spawns)
    if entry is not None:
        pro: dict[str, str] = {"entry": SIDE_ABBR[entry]}
        if flank is not None and flank != entry:
            pro["flank"] = SIDE_ABBR[flank]
        payload["pro"] = pro
    if base.hidden_bottom:
        payload["hidden_bottom"] = 1
    return payload


def build_bb_messages(base: BaseAnalysis, army: list[ArmySlot], spawns: list[SpawnPoint],
                      ctx: BBBattleContext | None = None, memory_block: str = "") -> list[dict]:
    data = json.dumps(build_bb_payload(base, army, spawns, ctx), ensure_ascii=False, separators=(",", ":"))
    return [
        {"role": "system", "content": build_bb_system_prompt(army, spawns, memory_block)},
        {"role": "user", "content": data},
    ]


def bb_retry_message(errors: list[str]) -> dict:
    lines = "\n".join(f"- {e}" for e in errors[:10])
    return {"role": "user", "content": f"JSON tidak valid:\n{lines}\nKirim ulang JSON lengkap saja."}


# ---------- Parser ----------

def _as_int(v: Any) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str) and v.strip().lstrip("-").isdigit():
        return int(v.strip())
    return None


def _can_ability(slot: ArmySlot) -> bool:
    return slot.kind == "hero" or auto_troop_ability(slot)


def _resolve_bb_deploy(raw: dict[str, Any], slot: ArmySlot, count: int, spawns: list[SpawnPoint],
                       base: BaseAnalysis, army: list[ArmySlot]) -> tuple[list[tuple[SpawnPoint, int]] | None, str | None]:
    single = slot.kind in config.BB_SINGLE_POINT_KINDS
    usable = {sp.id: sp for sp in spawns}
    if raw.get("spawn_id") is not None or "side" not in raw:
        sid = _as_int(raw.get("spawn_id"))
        if sid is None or sid not in usable:
            return None, f"spawn_id {raw.get('spawn_id')!r} tidak ada, pakai side"
        anchor = usable[sid]
        if single:
            return [(anchor, count)], None
        return bb_spread_targets(side_spawns_sorted(spawns, anchor.side), count, base, army, anchor,
                                 unit=slot.name), None
    side = parse_side(raw.get("side"))
    if side is None:
        return None, f"side {raw.get('side')!r} tidak dikenal, pilih TL/TR/BL/BR"
    ordered = side_spawns_sorted(spawns, side)
    if not ordered:
        have = sorted({SIDE_ABBR[sp.side] for sp in spawns})
        return None, f"side {SIDE_ABBR[side]} tidak punya spawn point, pilih dari {have}"
    if single:
        return [(ordered[len(ordered) // 2], count)], None
    return bb_spread_targets(ordered, count, base, army, unit=slot.name), None


def parse_bb_plan(text: str, base: BaseAnalysis, army: list[ArmySlot], spawns: list[SpawnPoint],
                  ctx: BBBattleContext | None = None) -> ParsedPlan:
    """Parse + validasi jawaban LLM Builder Base. Repair (buang action invalid), bukan retry.

    PlanError hanya kalau JSON rusak/struktur salah atau tidak ada satu pun deploy valid.
    """
    data = extract_json(_strip_think(text))
    if isinstance(data, list):
        data = {"actions": data}
    if not isinstance(data, dict) or not isinstance(data.get("actions"), list):
        raise PlanError(['JSON harus objek {"reasoning": str, "actions": [...]}'])

    raw_actions = [r for r in data["actions"] if not (isinstance(r, dict) and r.get("type") == "end")]
    if len(raw_actions) > config.BB_LLM_MAX_ACTIONS:
        log.info("LLM BB memberi %d action, dipotong ke %d", len(raw_actions), config.BB_LLM_MAX_ACTIONS)
        raw_actions = raw_actions[: config.BB_LLM_MAX_ACTIONS]
    reasoning = data.get("reasoning", "")
    reasoning = reasoning if isinstance(reasoning, str) else str(reasoning)
    reasoning = " ".join(reasoning.strip().split(". ")[: config.BB_REASONING_MAX_SENTENCES])

    slots: dict[str, ArmySlot] = {}
    for s in army:
        slots.setdefault(s.name, s)
    dropped: list[tuple[int, str]] = []
    used: dict[str, int] = {}
    items: list[tuple[int, int, dict[str, Any]]] = []
    deploy_pts: dict[int, list[tuple[SpawnPoint, int]]] = {}

    for i, raw in enumerate(raw_actions):
        err = _check_bb_action(raw, slots, used, spawns, base, army, deploy_pts, i)
        if err:
            dropped.append((i, err))
        else:
            items.append((_as_int(raw["t_ms"]), i, raw))  # type: ignore[arg-type]

    # hero_ability hanya setelah unit di-deploy; hero maks N kali per stage dengan jeda recharge.
    ordered_items = sorted(items, key=lambda x: (x[0], _ACTION_ORDER[x[2]["type"]], x[1]))
    deployed_at: dict[str, int] = {}
    for t, _, r in ordered_items:
        if r["type"] == "deploy":
            deployed_at.setdefault(r["unit"], t)
    kept, uses = [], Counter()
    last_hero_ability_t: dict[str, int] = {}
    for t, i, r in ordered_items:
        if r["type"] == "hero_ability":
            unit = r["unit"]
            dt = deployed_at.get(unit)
            if dt is None or dt > t:
                dropped.append((i, f"hero_ability {unit!r} sebelum unit itu di-deploy"))
                continue
            if slots[unit].kind == "hero":
                prev_t = last_hero_ability_t.get(unit)
                if prev_t is not None and (t - prev_t) < config.BB_HERO_ABILITY_RECHARGE_MS:
                    dropped.append((
                        i,
                        f"hero_ability {unit!r} terlalu cepat ({t - prev_t} ms < recharge "
                        f"{config.BB_HERO_ABILITY_RECHARGE_MS} ms)",
                    ))
                    continue
                if uses[unit] >= config.BB_HERO_MAX_ABILITY_USES_PER_STAGE:
                    dropped.append((i, f"hero_ability {unit!r} melebihi "
                                       f"{config.BB_HERO_MAX_ABILITY_USES_PER_STAGE}x per stage"))
                    continue
                uses[unit] += 1
                last_hero_ability_t[unit] = t
        kept.append((t, i, r))
    items = kept

    _respread_baby_dragon_camps(items, deploy_pts, spawns, base, army)
    zone = SafeZone(base, army)
    for _, i, r in items:
        if r["type"] == "deploy":
            deploy_pts[i] = zone.safe_pairs(deploy_pts[i], r["unit"])
    if not any(r["type"] == "deploy" for _, _, r in items):
        raise PlanError([f"actions[{i}]: {m}" for i, m in sorted(dropped)]
                        + ["plan wajib punya minimal satu deploy yang valid"])

    # Deploy -> burst per unit, diserialisasi (anti-interleave); ability disusun ulang dari
    # waktu deploy final + troop ability otomatis.
    fast = bool(ctx.fast_deploy) if ctx is not None else False
    bursts: list[_Burst] = []
    keyed: list[tuple[int, int, tuple[int, ...], Action]] = []
    llm_abilities: list[tuple[int, tuple[int, ...], str]] = []
    for t, i, r in items:
        typ, unit = r["type"], r.get("unit")
        if typ == "wait":
            keyed.append((t, _ACTION_ORDER["wait"], (i,), Action(t, "wait", note="tunggu")))
        elif typ == "hero_ability":
            llm_abilities.append((t, (i,), unit))
        else:
            single = slots[unit].kind in config.BB_SINGLE_POINT_KINDS
            taps = _taps(unit, deploy_pts[i], single)
            bursts.extend(_unit_bursts(unit, t, (i,), taps, fast, len(bursts)))
    serialize_bursts(bursts, fast)
    keyed += _burst_actions(bursts) + _schedule_abilities(bursts, slots, fast, llm_abilities)
    actions = [a for *_, a in sorted(keyed, key=lambda x: x[:3])]
    reasons = [f"actions[{i}]: {m}" for i, m in sorted(dropped, key=lambda x: x[0])]
    for d in reasons:
        log.warning("repair BB: action dibuang, %s", d)
    actions.append(Action(max((a.t_ms for a in actions), default=0), "end"))
    return ParsedPlan(actions, reasoning, tuple(reasons))


def _respread_baby_dragon_camps(items: list[tuple[int, int, dict[str, Any]]],
                                deploy_pts: dict[int, list[tuple[SpawnPoint, int]]],
                                spawns: list[SpawnPoint], base: BaseAnalysis, army: list[ArmySlot]) -> None:
    """Deploy LLM: >= 2 deploy camp baby_dragon di sisi yang sama -> sebar ujung ke ujung."""
    by_side: dict[Side, list[int]] = {}
    for _, i, r in sorted(items, key=lambda x: (x[0], x[1])):
        pts = deploy_pts.get(i)
        if r["type"] == "deploy" and pts and _is_baby_dragon(r.get("unit")):
            by_side.setdefault(pts[0][0].side, []).append(i)
    units = {i: r["unit"] for _, i, r in items}
    for side, idxs in by_side.items():
        if len(idxs) < 2:
            continue
        ordered = side_spawns_sorted(spawns, side)
        camps = [(units[i], sum(n for _, n in deploy_pts[i])) for i in idxs]
        for i, pairs in zip(idxs, bb_split_camp_points(ordered, camps, base, army)):
            if pairs:
                deploy_pts[i] = pairs


def _check_bb_action(raw: Any, slots: dict[str, ArmySlot], used: dict[str, int], spawns: list[SpawnPoint],
                     base: BaseAnalysis, army: list[ArmySlot],
                     deploy_pts: dict[int, list[tuple[SpawnPoint, int]]], i: int) -> str | None:
    if not isinstance(raw, dict):
        return "harus objek"
    typ = raw.get("type")
    if typ == "spell":
        return "spell tidak ada di Builder Base"
    if typ not in BB_ACTION_TYPES:
        return f"type {typ!r} tidak dikenal, pilih {list(BB_ACTION_TYPES)}"
    t = _as_int(raw.get("t_ms"))
    if t is None or t < 0:
        return "t_ms wajib integer >= 0"
    if t > config.BB_MAX_T_MS:
        return f"t_ms {t} melebihi batas maksimum {config.BB_MAX_T_MS}"
    if typ == "wait":
        return None
    unit = raw.get("unit")
    slot = slots.get(unit) if isinstance(unit, str) else None
    if slot is None:
        return f"unit {unit!r} tidak ada di army"
    if not slot.ready:
        return f"unit {unit!r} tidak ready, jangan dipakai"
    if slot.kind not in BB_DEPLOY_KINDS:
        return f"{unit!r} kind={slot.kind} tidak ada di Builder Base"
    if typ == "hero_ability":
        return None if _can_ability(slot) else (
            f"hero_ability hanya untuk hero/troop ber-active-ability, {unit!r} tidak punya")
    count = _as_int(raw.get("count", 1))
    if count is None or count < 1:
        return "count wajib integer >= 1"
    if slot.kind == "hero":
        count = 1
    total = used.get(unit, 0) + count
    if total > slot.count:
        return f"total count {unit!r} = {total} melebihi jumlah {slot.count}"
    pts, err = _resolve_bb_deploy(raw, slot, count, spawns, base, army)
    if err:
        return err
    deploy_pts[i] = pts  # type: ignore[assignment]
    used[unit] = total
    return None


# ---------- BBStrategy ----------

_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="bb-strategy-llm")


class _Fallback(Exception):
    """Alasan pindah ke rule-based."""


def _default_factory(timeout_s: float) -> LLMCall:
    # Client 9Router yang sama dengan Home Village (temperature/max_tokens strategy.config
    # bernilai sama dengan BB_LLM_TEMPERATURE / BB_LLM_MAX_TOKENS).
    return make_openai_llm(timeout_s)


class BBStrategy:
    """Strategy Builder Base: LLM (opsional) + fallback `bb_rule_based_plan`.

    `llm`: callable (messages, timeout_s) -> str | LLMResponse; None = client dari env,
    dibuat sekali saat pertama dipakai. Gagal dibuat / timeout / JSON invalid -> rule-based.
    `use_llm=False`: langsung rule-based (offline, tanpa API).
    `memory`: opsional (mis. `strategy.memory`); `recall_for_prompt("builder", base, army,
    stage=...)` disisipkan ke prompt. Error memori diabaikan (prompt tanpa memori).
    """

    def __init__(self, llm: LLMCall | None = None, total_timeout_s: float = config.BB_LLM_TOTAL_TIMEOUT_S,
                 retries: int = config.BB_LLM_RETRIES_ON_INVALID,
                 llm_factory: Callable[[float], LLMCall] = _default_factory,
                 context: BBBattleContext | None = None, use_llm: bool = True,
                 memory: Any = None) -> None:
        self._llm = llm
        self._factory = llm_factory
        self.total_timeout_s = total_timeout_s
        self.retries = retries
        self.context = context or BBBattleContext()
        self.use_llm = use_llm
        self.last_fallback_reason: str | None = None
        self.last_repairs: list[str] = []
        self.memory = memory
        self.last_memory_block = ""

    def _recall(self, base: BaseAnalysis, army: list[ArmySlot], stage: BBStage) -> str:
        if self.memory is None:
            return ""
        recall_fn = getattr(self.memory, "recall_for_prompt", None)
        if not callable(recall_fn):
            return ""
        try:
            block = recall_fn("builder", base, army, stage=stage)
        except Exception as e:
            log.warning("recall memori BB gagal, prompt tanpa memori: %s", e)
            return ""
        return block if isinstance(block, str) else ""

    def plan_attack(self, base: BaseAnalysis, army: list[ArmySlot]) -> BattlePlan:
        return self.plan_stage(base, army, stage=1)

    def plan_stage(self, base: BaseAnalysis, army: list[ArmySlot], stage: BBStage = 1) -> BattlePlan:
        ctx = replace(self.context, stage=stage)
        self.last_fallback_reason = None
        self.last_repairs = []
        t0 = time.monotonic()
        try:
            if not self.use_llm:
                raise _Fallback("LLM dimatikan (use_llm=False)")
            plan = self._plan_llm(base, army, ctx)
        except _Fallback as fb:
            self.last_fallback_reason = str(fb)
            log.warning("BB stage %d fallback rule-based: %s", stage, fb)
            plan = bb_rule_based_plan(base, army, ctx, reason=str(fb))
        log.info("BB plan_stage %d selesai %.2fs (%d action, fallback=%s, repair=%d)", stage,
                 time.monotonic() - t0, len(plan.actions), self.last_fallback_reason is not None,
                 len(self.last_repairs))
        return plan

    def _get_llm(self) -> LLMCall:
        if self._llm is None:
            try:
                self._llm = self._factory(self.total_timeout_s)
            except Exception as e:
                raise _Fallback(f"client LLM tidak bisa dibuat: {e}") from e
        return self._llm

    def _plan_llm(self, base: BaseAnalysis, army: list[ArmySlot], ctx: BBBattleContext) -> BattlePlan:
        deadline = time.monotonic() + self.total_timeout_s
        spawns = usable_spawn_points(base, army)
        if not spawns:
            raise _Fallback("tidak ada spawn point yang bisa dipakai")
        if not _ready(army):
            raise _Fallback("tidak ada troop/hero ready")
        llm = self._get_llm()
        self.last_memory_block = self._recall(base, army, ctx.stage)
        messages = build_bb_messages(base, army, spawns, ctx, memory_block=self.last_memory_block)
        last_err: PlanError | None = None
        for attempt in range(1, self.retries + 2):
            remaining = deadline - time.monotonic()
            if remaining < config.BB_LLM_MIN_ATTEMPT_S:
                raise _Fallback(f"timeout {self.total_timeout_s:g}s habis (percobaan {attempt})"
                                + (f", error terakhir: {last_err}" if last_err else ""))
            resp = self._call(llm, messages, remaining)
            try:
                parsed = parse_bb_plan(resp.text, base, army, spawns, ctx)
            except PlanError as e:
                last_err = e
                log.info("LLM BB percobaan %d invalid: %s", attempt, e)
                if resp.text and resp.text.strip():
                    messages = messages + [{"role": "assistant", "content": resp.text}, bb_retry_message(e.errors)]
                else:
                    messages = messages + [bb_retry_message(e.errors)]
                continue
            self.last_repairs = list(parsed.dropped)
            return BattlePlan(parsed.actions, reasoning=f"BB stage {ctx.stage}: {parsed.reasoning or 'LLM'}")
        raise _Fallback(f"JSON tetap invalid setelah {self.retries} retry: {last_err}")

    def _call(self, llm: LLMCall, messages: list[dict], remaining: float) -> LLMResponse:
        fut = _POOL.submit(llm, messages, remaining)
        try:
            out = fut.result(timeout=remaining)
        except FutureTimeout as e:
            fut.cancel()
            raise _Fallback(f"timeout {self.total_timeout_s:g}s") from e
        except Exception as e:
            if isinstance(e, TimeoutError) or "timeout" in type(e).__name__.lower():
                raise _Fallback(f"timeout request: {e}") from e
            raise _Fallback(f"request LLM gagal: {type(e).__name__}: {e}") from e
        return out if isinstance(out, LLMResponse) else LLMResponse(str(out))
