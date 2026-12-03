"""Parse + validasi jawaban LLM menjadi list[Action].

LLM tidak pernah memberi koordinat. Ia memakai id:
- deploy : `spawn_id` (id dari spawn point yang boleh dipakai)
- spell  : `target` = "TH" | "CORE" | "D<i>" (indeks base.defenses) | "PATH<n>"
           (titik n/PATH_SEGMENTS di jalur spawn sisi serang -> core, khusus spell
           di config.PATH_TARGET_SPELLS)
Koordinat dipetakan di sini.

Action "end" dari LLM dibuang; parser menambah satu "end" di akhir plan. "end" artinya
executor berhenti mengirim aksi, BUKAN menekan tombol Akhiri Serangan.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from core.contracts import Action, ArmySlot, BaseAnalysis, Point, SpawnPoint

from . import config
from .geometry import centroid, core_target, main_side, path_point

ACTION_TYPES = ("deploy", "spell", "hero_ability", "wait", "end")
NOTE_MAX_LEN = 80
REASONING_MAX_SENTENCES = 2

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_DEF_RE = re.compile(r"^D(\d+)$")
_PATH_RE = re.compile(r"^PATH(\d+)$")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


class PlanError(ValueError):
    """Jawaban LLM tidak bisa dipakai. `errors` dikirim balik ke LLM saat retry."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass(frozen=True)
class ParsedPlan:
    actions: list[Action]
    reasoning: str


def extract_json(text: str) -> Any:
    """Ambil objek JSON pertama yang berisi "actions" dari teks bebas (code fence, <think>, dll)."""
    if not text or not text.strip():
        raise PlanError(["jawaban kosong"])
    cleaned = _THINK_RE.sub("", text)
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

    reasoning = data.get("reasoning", "")
    reasoning = _short_reasoning(reasoning if isinstance(reasoning, str) else str(reasoning))

    slots: dict[str, ArmySlot] = {}
    for s in army:
        slots.setdefault(s.name, s)
    usable = {sp.id: sp for sp in spawns}
    all_ids = {sp.id for sp in base.spawn_points}

    errors: list[str] = []
    used: dict[str, int] = {}
    # (t_ms, indeks asli, raw dict) untuk action yang lolos validasi per-item
    items: list[tuple[int, int, dict[str, Any]]] = []

    for i, raw in enumerate(data["actions"]):
        where = f"actions[{i}]"
        if not isinstance(raw, dict):
            errors.append(f"{where}: harus objek")
            continue
        typ = raw.get("type")
        if typ not in ACTION_TYPES:
            errors.append(f"{where}: type {typ!r} tidak dikenal, pilih {list(ACTION_TYPES)}")
            continue
        t = _as_int(raw.get("t_ms"))
        if t is None or t < 0:
            errors.append(f"{where}: t_ms wajib integer >= 0")
            continue
        if typ in ("wait", "end"):
            if typ == "wait":
                items.append((t, i, raw))
            continue

        unit = raw.get("unit")
        slot = slots.get(unit) if isinstance(unit, str) else None
        if slot is None:
            errors.append(f"{where}: unit {unit!r} tidak ada di army")
            continue
        if not slot.ready:
            errors.append(f"{where}: unit {unit!r} tidak ready, jangan dipakai")
            continue

        if typ == "hero_ability":
            if slot.kind != "hero":
                errors.append(f"{where}: hero_ability hanya untuk hero, {unit!r} kind={slot.kind}")
                continue
            items.append((t, i, raw))
            continue

        if typ == "spell" and slot.kind != "spell":
            errors.append(f"{where}: {unit!r} bukan spell, pakai type deploy")
            continue
        if typ == "deploy" and slot.kind == "spell":
            errors.append(f"{where}: {unit!r} adalah spell, pakai type spell")
            continue

        count = _as_int(raw.get("count", 1))
        if count is None or count < 1:
            errors.append(f"{where}: count wajib integer >= 1")
            continue
        used[unit] = used.get(unit, 0) + count
        if used[unit] > slot.count:
            errors.append(f"{where}: total count {unit!r} = {used[unit]} melebihi jumlah {slot.count}")
            continue

        if typ == "deploy":
            sid = _as_int(raw.get("spawn_id"))
            if sid is None or sid not in usable:
                if sid in all_ids:
                    errors.append(f"{where}: spawn_id {sid} tertutup bar troop (hidden_bottom), pilih lain")
                else:
                    errors.append(f"{where}: spawn_id {raw.get('spawn_id')!r} tidak ada, pilih dari {sorted(usable)}")
                continue
        else:
            target = raw.get("target")
            err = _check_target(target, unit, base)
            if err:
                errors.append(f"{where}: {err}")
                continue
        items.append((t, i, raw))

    deploy_spawns = [usable[_as_int(r["spawn_id"])] for _, _, r in items if r["type"] == "deploy"]  # type: ignore[index]
    if not errors and not deploy_spawns:
        errors.append("plan wajib punya minimal satu deploy")

    # hero_ability hanya setelah hero itu di-deploy
    deployed_at: dict[str, int] = {}
    for t, _, r in sorted(items, key=lambda x: (x[0], x[1])):
        if r["type"] == "deploy":
            deployed_at.setdefault(r["unit"], t)
    for t, i, r in items:
        if r["type"] == "hero_ability":
            dt = deployed_at.get(r["unit"])
            if dt is None or dt > t:
                errors.append(f"actions[{i}]: hero_ability {r['unit']!r} sebelum hero itu di-deploy")

    # PATH<n>: jalur dari centroid spawn sisi serang utama ke core
    path_origin: Point | None = None
    side = main_side(deploy_spawns)
    if side is not None:
        path_origin = centroid(sp.pos for sp in deploy_spawns if sp.side == side)
    core = core_target(base)

    if errors:
        raise PlanError(errors)

    actions: list[Action] = []
    for t, i, r in sorted(items, key=lambda x: (x[0], x[1])):
        typ = r["type"]
        note = _short_note(r.get("note", ""))
        if typ == "wait":
            actions.append(Action(t, "wait", note=note))
        elif typ == "hero_ability":
            actions.append(Action(t, "hero_ability", r["unit"], note=note))
        elif typ == "deploy":
            sp = usable[_as_int(r["spawn_id"])]  # type: ignore[index]
            actions.append(Action(t, "deploy", r["unit"], sp.pos, _as_int(r.get("count", 1)) or 1, note))
        else:
            pos = _resolve_target(r["target"], base, path_origin, core)
            if pos is None:
                errors.append(f"actions[{i}]: target {r['target']!r} tidak bisa dihitung (core/spawn tidak diketahui)")
                continue
            actions.append(Action(t, "spell", r["unit"], pos, _as_int(r.get("count", 1)) or 1, note))
    if errors:
        raise PlanError(errors)

    end_t = actions[-1].t_ms if actions else 0
    actions.append(Action(end_t, "end"))
    return ParsedPlan(actions, reasoning)


def _short_note(note: Any) -> str:
    words = (note if isinstance(note, str) else str(note)).split()
    return " ".join(words[: config.NOTE_MAX_WORDS])[:NOTE_MAX_LEN]


def _short_reasoning(text: str) -> str:
    return " ".join(_SENTENCE_END_RE.split(text.strip())[:REASONING_MAX_SENTENCES])


def _check_target(target: Any, unit: str, base: BaseAnalysis) -> str | None:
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
        if unit not in config.PATH_TARGET_SPELLS:
            return f"target PATH hanya untuk {sorted(config.PATH_TARGET_SPELLS)}, bukan {unit!r}"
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
