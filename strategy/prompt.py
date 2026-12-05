"""Prompt LLM: base + army -> pesan chat. Output diminta JSON (tanpa response_format).

Payload ringkas: hanya field yang dipakai LLM (tanpa confidence, loot, slot_pos,
unit yang tidak ready), JSON tanpa spasi, sisi disingkat (TL/TR/BL/BR), koordinat int.
Spawn point dikirim SATU per sisi (titik tengah sisi) sebagai gambaran letak sisi:
LLM cukup memilih `side`; parser yang menyebar troop ke spawn point bersebelahan.
Baris `spawns` tetap [id, side, x, y] supaya format lama (spawn_id) masih bisa dipakai.

Katalog unit (strategy/catalog.py): HANYA troop peran tank (tank/tank_damage) yang ada di
army dikirim sebagai `tank`: [unit, ...] (+ tips "troop di tank dulu"), bukan seluruh
katalog; nama unit lain sudah cukup jelas bagi LLM (hemat token). Spell PATH/defense
mengikuti config + metadata katalog (jump/invisibility/recall/poison -> PATH; earthquake/overgrowth/...
-> defense); aturan lightning/freeze -> defense dan rage/haste/heal/clone -> PATH tetap.
"""

from __future__ import annotations

import json

from core.contracts import ArmySlot, BaseAnalysis, Side, SpawnPoint

from . import config
from .catalog import deploy_wave, is_defense_spell, is_path_spell, lookup_unit
from .geometry import SIDE_ABBR, core_target, side_spawns_sorted

_PATH_MAX = config.PATH_SEGMENTS - 1

# Prompt sistem dibangun per base: HANYA menawarkan sisi/target yang benar-benar ada
# (TH hanya kalau terdeteksi, D<i> hanya defense terdeteksi, sisi hanya yang punya spawn).
_HEAD = """Perencana serangan Clash of Clans. Balas HANYA 1 objek JSON, tanpa markdown, tanpa penjelasan.
Input: spawns=[id,side,x,y] (1 per sisi), def=[id,label,x,y], army=[unit,kind,count]; hidden_bottom=1: sisi B* bisa tidak lengkap.
Aturan:
- unit HANYA dari army. Pakai SEMUA isi army: total count per unit = army.
- deploy troop/siege/hero/clan_castle: "side" {sides}. Troop otomatis disebar di sisi itu; cukup 1 deploy per unit.
{spell_rule}
- hero_ability setelah hero di-deploy. t_ms naik, tanpa end.
- Maks {max_actions} action. Tanpa note. reasoning 1 kalimat pendek.
Format:
{example}
Tips: 1 sisi (utamakan weak), {first}, hero sesudahnya{tips}."""


def spell_targets(base: BaseAnalysis, army: list[ArmySlot]) -> tuple[list[str], list[str]]:
    """(target TH/CORE/D<i> yang ada, spell army yang boleh PATH) untuk base ini.

    Konsisten dengan parse._check_target: CORE ada kalau core_center atau TH ada,
    PATH butuh CORE. Kosong semua -> prompt melarang spell (parse membuang spell).
    """
    targets: list[str] = []
    if base.town_hall is not None:
        targets.append("TH")
    has_core = core_target(base) is not None
    if has_core:
        targets.append("CORE")
    n = len(base.defenses)
    if n == 1:
        targets.append("D0")
    elif n > 1:
        targets.append(f"D0..D{n - 1}")
    path_spells = sorted({s.name for s in _ready(army)
                          if s.kind == "spell" and (is_path_spell(s.name) or lookup_unit(s.name) is None)})
    return targets, path_spells if has_core else []


def tank_units(army: list[ArmySlot]) -> list[str]:
    """Troop ready di army dengan peran tank/tank_damage di katalog (urutan army), mis.
    ["pekka", "yeti"]. Unit yang tidak dikenal katalog dilewati."""
    return list(dict.fromkeys(s.name for s in _ready(army) if s.kind == "troop" and deploy_wave(s.name) == 0))


def _ready(army: list[ArmySlot]) -> list[ArmySlot]:
    return [s for s in army if s.ready and s.count > 0]


def build_system_prompt(base: BaseAnalysis, army: list[ArmySlot], spawns: list[SpawnPoint]) -> str:
    sides = [SIDE_ABBR[sp.side] for sp in _side_rep(spawns)] or ["TL", "TR", "BL", "BR"]
    ready = _ready(army)
    has_spell = any(s.kind == "spell" for s in ready)
    targets, path_spells = spell_targets(base, army)
    all_targets = targets + ([f"PATH1..PATH{_PATH_MAX}"] if path_spells else [])

    if not has_spell:
        spell_rule = "- tidak ada spell di army: jangan pakai type spell."
    elif not all_targets:
        spell_rule = "- tidak ada target spell yang valid: JANGAN pakai spell."
    else:
        spell_rule = f"- spell: target {'|'.join(all_targets)}"
        if path_spells:
            spell_rule += f" (PATH hanya {'/'.join(path_spells)}, jalur sisi serang->core)"
        spell_rule += "."

    ex = [{"t_ms": 0, "type": "deploy", "unit": "a", "side": sides[0], "count": 9}]
    if has_spell and all_targets:
        ex.append({"t_ms": 3000, "type": "spell", "unit": "b", "target": all_targets[0].split("..")[0], "count": 2})
    if any(s.kind == "hero" for s in ready):
        ex.append({"t_ms": 6000, "type": "hero_ability", "unit": "c"})
    example = json.dumps({"reasoning": "..", "actions": ex}, separators=(",", ":"))

    tips = ""
    if has_spell and all_targets:
        tips = ", spell rusak ke def dekat jalur" if base.defenses else ""
        tips += f", {'/'.join(path_spells)} di PATH" if path_spells else ""
        frz = sorted({s.name for s in ready if s.kind == "spell" and is_defense_spell(s.name)}
                     - config.LIGHTNING_UNITS)
        if frz and base.defenses:
            tips += f", {'/'.join(frz)} ke defense (D<i>)"
        ads = [f"D{i}" for i, d in enumerate(base.defenses) if d.label == config.AIR_DEFENSE_LABEL]
        zap = sorted({s.name for s in ready if s.kind == "spell"} & config.LIGHTNING_UNITS)
        if ads and zap:
            tips += f", {'/'.join(zap)} ke AD ({'/'.join(ads)})"
    first = "troop di tank dulu" if tank_units(army) else "troop utama dulu"
    return _HEAD.format(sides="|".join(sides), spell_rule=spell_rule, max_actions=config.LLM_MAX_ACTIONS,
                        example=example, tips=tips, first=first)


def _side_rep(spawns: list[SpawnPoint]) -> list[SpawnPoint]:
    """Satu spawn point per sisi (titik tengah sisi), urut Side."""
    out = []
    for side in Side:
        ordered = side_spawns_sorted(spawns, side)
        if ordered:
            out.append(ordered[len(ordered) // 2])
    return out


def build_payload(base: BaseAnalysis, army: list[ArmySlot], spawns: list[SpawnPoint]) -> dict:
    payload: dict = {}
    if base.weak_side:
        payload["weak"] = SIDE_ABBR[base.weak_side]
    if base.town_hall:
        payload["th"] = list(base.town_hall.bbox.center)
    if base.core_center:
        payload["core"] = list(base.core_center)
    if base.defenses:
        payload["def"] = [[f"D{i}", d.label, *d.bbox.center] for i, d in enumerate(base.defenses)]
    payload["spawns"] = [[sp.id, SIDE_ABBR[sp.side], *sp.pos] for sp in _side_rep(spawns)]
    payload["army"] = [[s.name, s.kind, s.count] for s in _ready(army)]
    tanks = tank_units(army)
    if tanks:
        payload["tank"] = tanks  # troop tank (katalog): deploy di gelombang awal
    if base.hidden_bottom:
        payload["hidden_bottom"] = 1  # sisi B* bisa tidak lengkap (tertutup bar troop)
    return payload


MEMORY_HEADER = "MEMORI TAKTIK & PLAYBOOK PRO:"


def with_memory(system: str, memory_context: str = "") -> str:
    """Tambahkan blok memori taktik (playbook pro + episode lalu) di akhir prompt sistem.
    `memory_context` kosong -> prompt tidak berubah sama sekali."""
    ctx = (memory_context or "").strip()
    if not ctx:
        return system
    return (f"{system}\n{MEMORY_HEADER}\n{ctx}\n"
            "Ikuti playbook: funnel 2 sudut dulu, tank lalu DPS utama, jangan tumpuk 1 titik.")


def build_messages(base: BaseAnalysis, army: list[ArmySlot], spawns: list[SpawnPoint],
                   memory_context: str = "") -> list[dict]:
    """Pesan chat. `memory_context` (opsional, dari StrategyMemory.recall_for_prompt)
    ditempel di akhir prompt sistem; kosong = output identik dengan sebelumnya."""
    data = json.dumps(build_payload(base, army, spawns), ensure_ascii=False, separators=(",", ":"))
    return [
        {"role": "system", "content": with_memory(build_system_prompt(base, army, spawns), memory_context)},
        {"role": "user", "content": data},
    ]


def retry_message(errors: list[str]) -> dict:
    lines = "\n".join(f"- {e}" for e in errors[:10])
    return {"role": "user", "content": f"JSON tidak valid:\n{lines}\nKirim ulang JSON lengkap saja."}
