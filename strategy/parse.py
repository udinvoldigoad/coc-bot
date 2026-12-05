"""Parse + validasi jawaban LLM menjadi list[Action].

LLM tidak pernah memberi koordinat. Ia memakai id:
- deploy : salah satu dari
    `side`      "TL"|"TR"|"BL"|"BR" (atau nama Side lengkap)  -> format utama
    `spawn_ids` [id, ...]  -> titik persis yang dipilih LLM (maks SPREAD_MAX_POINTS)
    `spawn_id`  id tunggal -> format lama, tetap diterima; dipakai sebagai PUSAT
                jendela spawn point bersebelahan di sisi spawn itu
  Troop (kind bukan hero/siege/clan_castle) disebar: `count` dibagi ke maksimal
  config.SPREAD_MAX_POINTS spawn point berjejer di sisi itu (urut sepanjang sisi),
  satu Action per titik dengan jeda config.SPREAD_STEP_MS. Kurang spawn -> pakai yang
  ada lalu tambah titik sintetis berjejer di garis sisi (geometry.spread_targets) supaya
  count >= 3 selalu dapat >= 3 titik; titik tidak pernah dapat count 0. Hero/siege/clan_castle selalu 1 titik
  (spawn_id itu sendiri, atau titik tengah sisi).
- spell  : `target` = "TH" | "CORE" | "D<i>" (indeks base.defenses) | "PATH<n>"
           (titik n/PATH_SEGMENTS di jalur spawn sisi serang -> core, khusus spell
           di config.PATH_TARGET_SPELLS + spell katalog spell_target="path" + spell
           tak dikenal di luar katalog)
Koordinat dipetakan di sini.

Maksimal config.LLM_MAX_ACTIONS action dari LLM (tanpa "end"); sisanya dipotong.
Batas ini dihitung SEBELUM ekspansi penyebaran.

Note dari LLM DIABAIKAN: note diisi kode secara deterministik (strategy/notes.py).
Semua titik deploy/spell lolos safe-zone HUD (strategy/hud.py): titik di tombol/teks HUD
digeser sepanjang garis sisi (spell: titik terdekat di luar mask). Lightning diarahkan ke
Air Defense kalau terdeteksi (notes.lightning_to_air_defense).

Repair, bukan retry: action yang invalid (unit tidak ada, target tidak ada, sisi tanpa
spawn, field salah, hero_ability sebelum hero di-deploy, count melebihi army) DIBUANG
satu per satu dengan log warning; alasannya di `ParsedPlan.dropped`. PlanError (-> retry
ke LLM) hanya kalau JSON rusak/strukturnya salah atau tidak ada satu pun deploy valid.

Action "end" dari LLM dibuang; parser menambah satu "end" di akhir plan. "end" artinya
executor berhenti mengirim aksi, BUKAN menekan tombol Akhiri Serangan.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from core.contracts import Action, ArmySlot, BaseAnalysis, Point, SpawnPoint

from . import config
from .catalog import SPELLS, is_path_spell, lookup_unit
from .geometry import (SIDE_ABBR, centroid, core_target, main_side, parse_side, path_point,
                       side_spawns_sorted, spread_deploy, spread_targets)
from .hud import SafeZone
from .notes import (HERO_ABILITY_NOTE, WAIT_NOTE, lightning_to_air_defense, single_note, spell_note,
                    target_label)

log = logging.getLogger(__name__)

ACTION_TYPES = ("deploy", "spell", "hero_ability", "wait", "end")

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
# <think> tanpa penutup (jawaban terpotong max_tokens): buang sampai akhir teks.
_THINK_OPEN_RE = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)
_DEF_RE = re.compile(r"^D(\d+)$")
_PATH_RE = re.compile(r"^PATH(\d+)$")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


class PlanError(ValueError):
    """Jawaban LLM tidak bisa dipakai (JSON rusak / tidak ada deploy valid setelah repair).

    `errors` dikirim balik ke LLM saat retry.
    """

    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass(frozen=True)
class ParsedPlan:
    actions: list[Action]
    reasoning: str
    dropped: tuple[str, ...] = ()  # alasan tiap action LLM yang dibuang saat repair


def extract_json(text: str) -> Any:
    """Ambil objek JSON pertama yang berisi "actions" dari teks bebas (code fence, <think>, dll)."""
    if not text or not text.strip():
        raise PlanError(["jawaban kosong"])
    cleaned = _THINK_OPEN_RE.sub("", _THINK_RE.sub("", text))
    if not cleaned.strip():
        raise PlanError(["jawaban hanya berisi <think> (terpotong?), tanpa JSON plan"])
    try:
        return json.loads(cleaned.strip())
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    fallback: Any = None
    for m in re.finditer(r"[{\[]", cleaned):
        try:
            obj, _ = decoder.raw_decode(cleaned, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "actions" in obj:
            return obj
        if fallback is None:
            fallback = obj
    if fallback is not None:
        return fallback
    raise PlanError(["tidak ada JSON yang valid di jawaban"])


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


def parse_plan(
    text: str,
    base: BaseAnalysis,
    army: list[ArmySlot],
    spawns: list[SpawnPoint],
) -> ParsedPlan:
    """Parse teks LLM. `spawns` = spawn point yang boleh dipakai (sudah difilter hidden_bottom)."""
    data = extract_json(text)
    if isinstance(data, list):
        data = {"actions": data}
    if not isinstance(data, dict) or not isinstance(data.get("actions"), list):
        raise PlanError(['JSON harus objek {"reasoning": str, "actions": [...]}'])

    raw_actions = [r for r in data["actions"] if not (isinstance(r, dict) and r.get("type") == "end")]
    if len(raw_actions) > config.LLM_MAX_ACTIONS:
        log.info("LLM memberi %d action, dipotong ke %d", len(raw_actions), config.LLM_MAX_ACTIONS)
        raw_actions = raw_actions[: config.LLM_MAX_ACTIONS]

    reasoning = data.get("reasoning", "")
    reasoning = _short_reasoning(reasoning if isinstance(reasoning, str) else str(reasoning))

    slots: dict[str, ArmySlot] = {}
    for s in army:
        slots.setdefault(s.name, s)
    usable = {sp.id: sp for sp in spawns}
    all_ids = {sp.id for sp in base.spawn_points}

    # Repair, bukan tolak: action invalid dibuang satu per satu (alasan di `dropped`),
    # sisanya dipakai. PlanError hanya kalau tidak ada satu pun deploy valid.
    dropped: list[tuple[int, str]] = []  # (indeks action, alasan)
    used: dict[str, int] = {}
    # (t_ms, indeks asli, raw dict) untuk action yang lolos validasi per-item
    items: list[tuple[int, int, dict[str, Any]]] = []
    # indeks action deploy -> [(spawn point, count)] hasil penyebaran
    deploy_pts: dict[int, list[tuple[SpawnPoint, int]]] = {}

    for i, raw in enumerate(raw_actions):
        err = _check_action(raw, slots, used, spawns, usable, all_ids, base, army, deploy_pts, i)
        if err:
            dropped.append((i, err))
            continue
        items.append((_as_int(raw["t_ms"]), i, raw))  # type: ignore[arg-type]

    # hero_ability hanya setelah hero itu di-deploy
    deployed_at: dict[str, int] = {}
    for t, _, r in sorted(items, key=lambda x: (x[0], x[1])):
        if r["type"] == "deploy":
            deployed_at.setdefault(r["unit"], t)
    kept = []
    for t, i, r in items:
        if r["type"] == "hero_ability":
            dt = deployed_at.get(r["unit"])
            if dt is None or dt > t:
                dropped.append((i, f"hero_ability {r['unit']!r} sebelum hero itu di-deploy"))
                continue
        kept.append((t, i, r))
    items = kept

    # Safe-zone HUD: titik yang jatuh di tombol/teks HUD digeser sepanjang garis sisi.
    zone = SafeZone(base, army)
    for i, r in ((i, r) for _, i, r in items if r["type"] == "deploy"):
        deploy_pts[i] = zone.safe_pairs(deploy_pts[i], r["unit"])
    deploy_spawns = [sp for _, i, r in items if r["type"] == "deploy" for sp, _ in deploy_pts[i]]
    if not deploy_spawns:
        raise PlanError(_fmt_dropped(dropped) + ["plan wajib punya minimal satu deploy yang valid"])

    # PATH<n>: jalur dari centroid spawn sisi serang utama ke core
    path_origin: Point | None = None
    side = main_side(deploy_spawns)
    if side is not None:
        path_origin = centroid(sp.pos for sp in deploy_spawns if sp.side == side)
    core = core_target(base)

    # (t_ms, prioritas, indeks asli, indeks titik, Action); sort stabil -> t_ms tidak menurun.
    # Prioritas: hero_ability (1) selalu SESUDAH deploy/spell/wait (0) pada t_ms yang sama,
    # supaya [ability t0, deploy t0] tidak pernah menekan ability sebelum hero turun.
    keyed: list[tuple[int, int, int, int, Action]] = []
    for t, i, r in items:
        typ = r["type"]
        # note LLM diabaikan: note diisi kode (deterministik)
        if typ == "wait":
            keyed.append((t, 0, i, 0, Action(t, "wait", note=WAIT_NOTE)))
        elif typ == "hero_ability":
            keyed.append((t, 1, i, 0, Action(t, "hero_ability", r["unit"], note=HERO_ABILITY_NOTE)))
        elif typ == "deploy":
            pts = deploy_pts[i]
            total, cum = sum(n for _, n in pts), 0
            single = slots[r["unit"]].kind in config.SINGLE_POINT_KINDS
            for j, (sp, n) in enumerate(pts):
                tj = t + j * config.SPREAD_STEP_MS
                cum += n
                note = single_note(r["unit"], sp.side) if single else f"{single_note(r['unit'], sp.side)} {cum}/{total}"
                keyed.append((tj, 0, i, j, Action(tj, "deploy", r["unit"], sp.pos, n, note)))
        else:
            pos = _resolve_target(r["target"], base, path_origin, core)
            if pos is None:
                dropped.append((i, f"target {r['target']!r} tidak bisa dihitung (core/spawn tidak diketahui)"))
                continue
            pos = zone.safe_point(pos, r["unit"])
            note = spell_note(r["unit"], target_label(r["target"], base))
            keyed.append((t, 0, i, 0, Action(t, "spell", r["unit"], pos, _as_int(r.get("count", 1)) or 1, note)))
    actions = [a for *_, a in sorted(keyed, key=lambda x: x[:4])]
    actions = lightning_to_air_defense(actions, base, army, zone)

    reasons = _fmt_dropped(dropped)
    for d in reasons:
        log.warning("repair: action dibuang, %s", d)
    end_t = actions[-1].t_ms if actions else 0
    actions.append(Action(end_t, "end"))
    return ParsedPlan(actions, reasoning, tuple(reasons))


def _fmt_dropped(dropped: list[tuple[int, str]]) -> list[str]:
    return [f"actions[{i}]: {msg}" for i, msg in sorted(dropped, key=lambda x: x[0])]


def _check_action(
    raw: Any,
    slots: dict[str, ArmySlot],
    used: dict[str, int],
    spawns: list[SpawnPoint],
    usable: dict[int, SpawnPoint],
    all_ids: set[int],
    base: BaseAnalysis,
    army: list[ArmySlot],
    deploy_pts: dict[int, list[tuple[SpawnPoint, int]]],
    i: int,
) -> str | None:
    """Validasi satu action. None = valid (deploy_pts/used diisi); selain itu alasan dibuang."""
    if not isinstance(raw, dict):
        return "harus objek"
    typ = raw.get("type")
    if typ not in ACTION_TYPES:
        return f"type {typ!r} tidak dikenal, pilih {list(ACTION_TYPES)}"
    t = _as_int(raw.get("t_ms"))
    if t is None or t < 0:
        return "t_ms wajib integer >= 0"
    if t > config.MAX_T_MS:
        return f"t_ms {t} melebihi batas {config.MAX_T_MS} (timer battle)"
    if typ == "wait":
        return None

    unit = raw.get("unit")
    slot = slots.get(unit) if isinstance(unit, str) else None
    if slot is None:
        return f"unit {unit!r} tidak ada di army"
    if not slot.ready:
        return f"unit {unit!r} tidak ready, jangan dipakai"

    if typ == "hero_ability":
        return None if slot.kind == "hero" else f"hero_ability hanya untuk hero, {unit!r} kind={slot.kind}"

    if typ == "spell" and slot.kind != "spell":
        return f"{unit!r} bukan spell, pakai type deploy"
    if typ == "deploy" and slot.kind == "spell":
        return f"{unit!r} adalah spell, pakai type spell"

    count = _as_int(raw.get("count", 1))
    if count is None or count < 1:
        return "count wajib integer >= 1"
    total = used.get(unit, 0) + count
    if total > slot.count:
        return f"total count {unit!r} = {total} melebihi jumlah {slot.count}"

    if typ == "deploy":
        pts, err = _resolve_deploy(raw, slot, count, spawns, usable, all_ids, base, army)
        if err:
            return err
        deploy_pts[i] = pts  # type: ignore[assignment]
    else:
        err = _check_target(raw.get("target"), unit, base, army)
        if err:
            return err
    used[unit] = total
    return None


def _short_reasoning(text: str) -> str:
    return " ".join(_SENTENCE_END_RE.split(text.strip())[: config.REASONING_MAX_SENTENCES])


def _spawn_error(sid: int | None, raw_id: Any, usable: dict[int, SpawnPoint], all_ids: set[int]) -> str | None:
    if sid is not None and sid in usable:
        return None
    if sid in all_ids:
        return f"spawn_id {sid} tertutup bar troop (hidden_bottom), pilih lain"
    return f"spawn_id {raw_id!r} tidak ada, pilih dari {sorted(usable)}"


def _resolve_deploy(
    raw: dict[str, Any],
    slot: ArmySlot,
    count: int,
    spawns: list[SpawnPoint],
    usable: dict[int, SpawnPoint],
    all_ids: set[int],
    base: BaseAnalysis,
    army: list[ArmySlot],
) -> tuple[list[tuple[SpawnPoint, int]] | None, str | None]:
    """Titik deploy + count per titik. Prioritas: spawn_ids, spawn_id (format lama), side."""
    single = slot.kind in config.SINGLE_POINT_KINDS

    if raw.get("spawn_ids") is not None:
        ids = raw["spawn_ids"]
        if not isinstance(ids, list) or not ids:
            return None, "spawn_ids wajib list id yang tidak kosong"
        pts: list[SpawnPoint] = []
        for v in ids:
            sid = _as_int(v)
            err = _spawn_error(sid, v, usable, all_ids)
            if err:
                return None, err
            if usable[sid] not in pts:  # type: ignore[index]
                pts.append(usable[sid])  # type: ignore[index]
        pts = pts[:1] if single else pts[: config.SPREAD_MAX_POINTS]
        if not single and len({sp.side for sp in pts}) == 1:
            # satu sisi: urut sepanjang sisi, tambah titik sintetis kalau kurang
            return spread_targets(side_spawns_sorted(pts, pts[0].side), count, base, army), None
        return spread_deploy(pts, count), None

    if "side" not in raw or raw.get("spawn_id") is not None:
        sid = _as_int(raw.get("spawn_id"))
        err = _spawn_error(sid, raw.get("spawn_id"), usable, all_ids)
        if err:
            return None, err
        anchor = usable[sid]  # type: ignore[index]
        if single:
            return [(anchor, count)], None
        ordered = side_spawns_sorted(spawns, anchor.side)
        return spread_targets(ordered, count, base, army, anchor), None

    side = parse_side(raw.get("side"))
    if side is None:
        return None, f"side {raw.get('side')!r} tidak dikenal, pilih TL/TR/BL/BR"
    ordered = side_spawns_sorted(spawns, side)
    if not ordered:
        have = sorted({SIDE_ABBR[sp.side] for sp in spawns})
        return None, f"side {SIDE_ABBR[side]} tidak punya spawn point, pilih dari {have}"
    if single:
        return [(ordered[len(ordered) // 2], count)], None
    return spread_targets(ordered, count, base, army), None


def _allowed_path_spells(army: list[ArmySlot] | tuple[ArmySlot, ...] = ()) -> list[str]:
    names = set(config.PATH_TARGET_SPELLS) | {u.name for u in SPELLS if u.spell_target == "path"}
    names |= {s.name for s in army if s.ready and s.count > 0 and s.kind == "spell" and lookup_unit(s.name) is None}
    return sorted(names)


def _check_target(
    target: Any,
    unit: str,
    base: BaseAnalysis,
    army: list[ArmySlot] | tuple[ArmySlot, ...] = (),
) -> str | None:
    if not isinstance(target, str):
        return "spell wajib punya target string"
    target = target.strip().upper()
    if target == "TH":
        return None if base.town_hall is not None else "target TH tidak ada (TH tidak terdeteksi)"
    if target == "CORE":
        return None if core_target(base) is not None else "target CORE tidak diketahui"
    m = _DEF_RE.match(target)
    if m:
        idx = int(m.group(1))
        return None if idx < len(base.defenses) else f"target {target} tidak ada, defense D0..D{len(base.defenses) - 1}"
    m = _PATH_RE.match(target)
    if m:
        n = int(m.group(1))
        if not 1 <= n < config.PATH_SEGMENTS:
            return f"target {target} tidak valid, pakai PATH1..PATH{config.PATH_SEGMENTS - 1}"
        if not (is_path_spell(unit) or lookup_unit(unit) is None):
            return f"target PATH hanya untuk spell jalur {_allowed_path_spells(army)}, bukan {unit!r}"
        return None
    return f"target {target!r} tidak dikenal (TH, CORE, D<i>, PATH<n>)"


def _resolve_target(target: str, base: BaseAnalysis, origin: Point | None, core: Point | None) -> Point | None:
    target = target.strip().upper()
    if target == "TH":
        return base.town_hall.bbox.center if base.town_hall else None
    if target == "CORE":
        return core
    m = _DEF_RE.match(target)
    if m:
        return base.defenses[int(m.group(1))].bbox.center
    m = _PATH_RE.match(target)
    if m and origin is not None and core is not None:
        return path_point(origin, core, int(m.group(1)))
    return None
