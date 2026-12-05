"""Strategy Builder Base (Desa Tukang): LLM + fallback rule-based offline.

Beda dengan Home Village:
- Tidak ada spell / clan castle / siege: hanya deploy troop & hero.
- Active ability troop (Boxer Giant, Bomber, Baby Dragon, Cannon Cart, Night Witch, Drop
  Ship, Power PEKKA, Electrofire Wizard) dijadwalkan sebagai `Action(type="hero_ability")`:
  executor men-tap `slot.slot_pos`, yang di game memicu ability troop maupun hero.
- Hero BB (Battle Machine / Battle Copter) punya ability charge yang terisi ulang: dipakai
  sampai `BB_HERO_MAX_ABILITY_USES_PER_STAGE` kali per stage.
- Battle 2 stage (BH6+). Stage 2 memakai army survivor + reinforcement yang dibaca ulang.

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
from dataclasses import replace
from typing import Any, Callable

from core.contracts import Action, ArmySlot, BaseAnalysis, BattlePlan, Point, Side, SpawnPoint
from strategy.geometry import (SIDE_ABBR, centroid, core_target, line_points, parse_side,
                               side_spawns_sorted, spread_deploy, spread_window, usable_spawn_points)
from strategy.hud import SafeZone
from strategy.llm import LLMCall, LLMResponse, make_openai_llm
from strategy.parse import ParsedPlan, PlanError, extract_json

from . import config
from .catalog import (ability_delay_ms, bb_deploy_wave, has_active_ability, is_air_army,
                      lookup_bb_building, lookup_bb_unit)
from .contracts import BBBattleContext, BBStage

log = logging.getLogger(__name__)

BB_DEPLOY_KINDS: frozenset[str] = frozenset({"troop", "hero"})
BB_ACTION_TYPES = ("deploy", "hero_ability", "wait")
HERO_ABILITY_NOTE = "hero ability"

_ACTION_ORDER: dict[str, int] = {"deploy": 0, "wait": 1, "hero_ability": 2}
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


def bb_spread_targets(ordered: list[SpawnPoint], count: int, base: BaseAnalysis, army: list[ArmySlot],
                      anchor: SpawnPoint | None = None) -> list[tuple[SpawnPoint, int]]:
    """Sebar `count` ke min(BB_SPREAD_MAX_POINTS, count) titik berjejer di satu sisi.

    Spawn cukup -> jendela spawn bersebelahan; kurang -> titik sintetis di garis sisi.
    """
    if not ordered:
        return []
    k = max(1, min(config.BB_SPREAD_MAX_POINTS, count))
    if len(ordered) >= k:
        return spread_deploy(spread_window(ordered, count, anchor, max_points=config.BB_SPREAD_MAX_POINTS), count)
    side = ordered[0].side
    return spread_deploy([SpawnPoint(-1, p, side) for p in line_points(ordered, k, base, army)], count)


# ---------- Pemilihan sisi ----------

def bb_side_threats(base: BaseAnalysis, army: list[ArmySlot], spawns: list[SpawnPoint]) -> dict[Side, int]:
    """Skor ancaman per sisi (yang punya spawn) untuk komposisi army sekarang.

    Tiap defense BB yang dikenali katalog menyumbang threat_air (army dominan udara) atau
    threat_ground ke sisi yang centroid spawn-nya paling dekat.
    """
    centers: dict[Side, Point] = {}
    for side in Side:
        c = centroid(sp.pos for sp in spawns if sp.side == side)
        if c is not None:
            centers[side] = c
    threats = {side: 0 for side in centers}
    if not centers:
        return threats
    air = is_air_army(army)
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


# ---------- Rule-based ----------

def _hero_ability_times(t_deploy: int, fast: bool) -> list[int]:
    uses = 1 if fast else config.BB_HERO_MAX_ABILITY_USES_PER_STAGE
    return [t_deploy + config.BB_HERO_FIRST_ABILITY_DELAY_MS + k * config.BB_HERO_ABILITY_RECHARGE_MS
            for k in range(uses)]


def bb_rule_based_plan(base: BaseAnalysis, army: list[ArmySlot], ctx: BBBattleContext | None = None,
                       reason: str = "", stage: BBStage | None = None) -> BattlePlan:
    """Timeline offline: wave 0 (tank) -> wave 1 (wall_breaker/hero) -> wave 2 (dps),
    lalu active ability troop (1x) dan ability hero (sampai 3x, fast_deploy 1x)."""
    ctx = ctx or BBBattleContext()
    if stage is not None:
        ctx = replace(ctx, stage=stage)
    prefix = f"BB stage {ctx.stage} " + (f"fallback rule-based ({reason})" if reason else "rule-based")
    spawns = usable_spawn_points(base, army)
    side = pick_bb_side(base, army, spawns)
    if side is None:
        return BattlePlan([Action(0, "end")], reasoning=f"{prefix}: tidak ada spawn point yang bisa dipakai")

    ordered = side_spawns_sorted(spawns, side)
    mid = ordered[len(ordered) // 2].pos
    zone = SafeZone(base, army)
    skipped = [s.name for s in army if s.ready and s.count > 0 and s.kind not in BB_DEPLOY_KINDS]
    if skipped:
        log.warning("Builder Base tidak punya %s: slot dilewati", skipped)
    usable = _ready(army)
    seq = [s for _, s in sorted(enumerate(usable), key=lambda x: (bb_deploy_wave(x[1].name), x[0]))]
    step = config.BB_FAST_STEP_MS if ctx.fast_deploy else config.BB_RULE_STEP_MS

    actions: list[Action] = []
    t = 0
    for slot in seq:
        if slot.kind == "hero":
            pos = zone.safe_group([mid], side, slot.name)[0]
            actions.append(Action(t, "deploy", slot.name, pos, 1, _deploy_note(slot.name, side)))
            times = _hero_ability_times(t, ctx.fast_deploy)
            for k, ta in enumerate(times, 1):
                actions.append(Action(ta, "hero_ability", slot.name, note=_hero_ability_note(k, len(times))))
        else:
            pts = zone.safe_pairs(bb_spread_targets(ordered, slot.count, base, army), slot.name)
            total, cum = sum(n for _, n in pts), 0
            for j, (sp, n) in enumerate(pts):
                cum += n
                actions.append(Action(t + j * config.BB_SPREAD_STEP_MS, "deploy", slot.name, sp.pos, n,
                                      _deploy_note(slot.name, side, cum, total)))
            t += (len(pts) - 1) * config.BB_SPREAD_STEP_MS
            if lookup_bb_unit(slot.name) is not None and has_active_ability(slot.name):
                actions.append(Action(t + ability_delay_ms(slot.name), "hero_ability", slot.name,
                                      note=_troop_ability_note(slot.name)))
        t += step

    actions.sort(key=lambda a: (a.t_ms, _ACTION_ORDER.get(a.type, 2)))  # stabil
    end_t = actions[-1].t_ms if actions else 0
    actions.append(Action(end_t, "end"))
    return BattlePlan(actions, reasoning=f"{prefix}: serang dari {side.value}")


# ---------- Prompt LLM ----------

_SYSTEM = """Perencana serangan Clash of Clans BUILDER BASE (Desa Tukang). Balas HANYA 1 objek JSON, tanpa markdown.
Input: stage=1|2 (stage 2 = survivor + reinforcement setelah stage 1), spawns=[id,side,x,y] (1 per sisi), def=[id,label,x,y], army=[unit,kind,count], ability=troop yang punya active ability, threat=skor bahaya per sisi untuk army ini.
Aturan:
- TIDAK ADA spell/clan castle di Builder Base: hanya type deploy, hero_ability, wait.
- unit HANYA dari army. Pakai SEMUA slot: total count per unit = army.
- deploy: "side" {sides}. Troop otomatis disebar; cukup 1 deploy per unit. Hero 1 titik.
- hero_ability: untuk hero (charge terisi ulang, maks {hero_uses}x per stage, jeda >= {recharge} ms) dan troop di "ability" (1x, beberapa detik setelah troop itu di-deploy). Selalu SETELAH unit itu di-deploy.
- t_ms naik, tanpa end. Maks {max_actions} action. Tanpa note. reasoning 1 kalimat pendek.
Format:
{example}
Tips: 1 sisi (utamakan weak, hindari threat tinggi), tank dulu, lalu wall breaker/hero, lalu dps."""


def _side_rep(spawns: list[SpawnPoint]) -> list[SpawnPoint]:
    out = []
    for side in Side:
        ordered = side_spawns_sorted(spawns, side)
        if ordered:
            out.append(ordered[len(ordered) // 2])
    return out


def build_bb_system_prompt(army: list[ArmySlot], spawns: list[SpawnPoint]) -> str:
    sides = [SIDE_ABBR[sp.side] for sp in _side_rep(spawns)] or ["TL", "TR", "BL", "BR"]
    ready = _ready(army)
    ex: list[dict[str, Any]] = [{"t_ms": 0, "type": "deploy", "unit": "a", "side": sides[0], "count": 4}]
    if any(s.kind == "hero" for s in ready):
        ex.append({"t_ms": 400, "type": "deploy", "unit": "h", "side": sides[0]})
        ex.append({"t_ms": 4400, "type": "hero_ability", "unit": "h"})
    example = json.dumps({"reasoning": "..", "actions": ex}, separators=(",", ":"))
    return _SYSTEM.format(sides="|".join(sides), hero_uses=config.BB_HERO_MAX_ABILITY_USES_PER_STAGE,
                          recharge=config.BB_HERO_ABILITY_RECHARGE_MS, max_actions=config.BB_LLM_MAX_ACTIONS,
                          example=example)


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
    ability = [s.name for s in ready if s.kind == "troop" and lookup_bb_unit(s.name) and has_active_ability(s.name)]
    if ability:
        payload["ability"] = ability
    threats = bb_side_threats(base, army, spawns)
    if any(threats.values()):
        payload["threat"] = {SIDE_ABBR[s]: v for s, v in threats.items()}
    if is_air_army(army):
        payload["air"] = 1
    if base.hidden_bottom:
        payload["hidden_bottom"] = 1
    return payload


def build_bb_messages(base: BaseAnalysis, army: list[ArmySlot], spawns: list[SpawnPoint],
                      ctx: BBBattleContext | None = None) -> list[dict]:
    data = json.dumps(build_bb_payload(base, army, spawns, ctx), ensure_ascii=False, separators=(",", ":"))
    return [
        {"role": "system", "content": build_bb_system_prompt(army, spawns)},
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
    if slot.kind == "hero":
        return True
    return slot.kind == "troop" and lookup_bb_unit(slot.name) is not None and has_active_ability(slot.name)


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
        return bb_spread_targets(side_spawns_sorted(spawns, anchor.side), count, base, army, anchor), None
    side = parse_side(raw.get("side"))
    if side is None:
        return None, f"side {raw.get('side')!r} tidak dikenal, pilih TL/TR/BL/BR"
    ordered = side_spawns_sorted(spawns, side)
    if not ordered:
        have = sorted({SIDE_ABBR[sp.side] for sp in spawns})
        return None, f"side {SIDE_ABBR[side]} tidak punya spawn point, pilih dari {have}"
    if single:
        return [(ordered[len(ordered) // 2], count)], None
    return bb_spread_targets(ordered, count, base, army), None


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

    zone = SafeZone(base, army)
    for _, i, r in items:
        if r["type"] == "deploy":
            deploy_pts[i] = zone.safe_pairs(deploy_pts[i], r["unit"])
    if not any(r["type"] == "deploy" for _, _, r in items):
        raise PlanError([f"actions[{i}]: {m}" for i, m in sorted(dropped)]
                        + ["plan wajib punya minimal satu deploy yang valid"])

    keyed: list[tuple[int, int, int, int, Action]] = []
    for t, i, r in items:
        typ, unit = r["type"], r.get("unit")
        prio = _ACTION_ORDER[typ]
        if typ == "wait":
            keyed.append((t, prio, i, 0, Action(t, "wait", note="tunggu")))
        elif typ == "hero_ability":
            note = HERO_ABILITY_NOTE if slots[unit].kind == "hero" else _troop_ability_note(unit)
            keyed.append((t, prio, i, 0, Action(t, "hero_ability", unit, note=note)))
        else:
            pts = deploy_pts[i]
            single = slots[unit].kind in config.BB_SINGLE_POINT_KINDS
            total, cum = sum(n for _, n in pts), 0
            for j, (sp, n) in enumerate(pts):
                tj = t + j * config.BB_SPREAD_STEP_MS
                cum += n
                note = _deploy_note(unit, sp.side) if single else _deploy_note(unit, sp.side, cum, total)
                keyed.append((tj, prio, i, j, Action(tj, "deploy", unit, sp.pos, n, note)))
    actions = [a for *_, a in sorted(keyed, key=lambda x: x[:4])]
    reasons = [f"actions[{i}]: {m}" for i, m in sorted(dropped, key=lambda x: x[0])]
    for d in reasons:
        log.warning("repair BB: action dibuang, %s", d)
    actions.append(Action(actions[-1].t_ms if actions else 0, "end"))
    return ParsedPlan(actions, reasoning, tuple(reasons))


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
    """

    def __init__(self, llm: LLMCall | None = None, total_timeout_s: float = config.BB_LLM_TOTAL_TIMEOUT_S,
                 retries: int = config.BB_LLM_RETRIES_ON_INVALID,
                 llm_factory: Callable[[float], LLMCall] = _default_factory,
                 context: BBBattleContext | None = None, use_llm: bool = True) -> None:
        self._llm = llm
        self._factory = llm_factory
        self.total_timeout_s = total_timeout_s
        self.retries = retries
        self.context = context or BBBattleContext()
        self.use_llm = use_llm
        self.last_fallback_reason: str | None = None
        self.last_repairs: list[str] = []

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
        messages = build_bb_messages(base, army, spawns, ctx)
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
