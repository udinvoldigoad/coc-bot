"""Prompt LLM: base + army -> pesan chat. Output diminta JSON (tanpa response_format).

Payload ringkas: hanya field yang dipakai LLM (tanpa confidence, loot, slot_pos,
unit yang tidak ready), JSON tanpa spasi, sisi disingkat (TL/TR/BL/BR), koordinat int.
Spawn point dikirim SATU per sisi (titik tengah sisi) sebagai gambaran letak sisi:
LLM cukup memilih `side`; parser yang menyebar troop ke spawn point bersebelahan.
Baris `spawns` tetap [id, side, x, y] supaya format lama (spawn_id) masih bisa dipakai.
"""

from __future__ import annotations

import json

from core.contracts import ArmySlot, BaseAnalysis, Side, SpawnPoint

from . import config
from .geometry import SIDE_ABBR, side_spawns_sorted

_PATH_MAX = config.PATH_SEGMENTS - 1

SYSTEM_PROMPT = f"""Perencana serangan Clash of Clans. Balas HANYA 1 objek JSON, tanpa markdown, tanpa penjelasan.
Input: spawns=[id,side,x,y] (1 per sisi), def=[id,label,x,y], army=[unit,kind,count]; hidden_bottom=1: sisi B* bisa tidak lengkap.
Aturan:
- deploy troop/siege/hero/clan_castle: "side" TL|TR|BL|BR. Troop otomatis disebar di sisi itu; cukup 1 deploy per unit.
- spell: target TH|CORE|D<i>|PATH1..PATH{_PATH_MAX} (PATH hanya {"/".join(sorted(config.PATH_TARGET_SPELLS))}, jalur sisi serang->core).
- Total count per unit <= army. hero_ability setelah hero di-deploy. t_ms naik, tanpa end.
- Maks {config.LLM_MAX_ACTIONS} action. note maks {config.NOTE_MAX_WORDS} kata (boleh kosong). reasoning 1 kalimat pendek.
Format:
{{"reasoning":"..","actions":[{{"t_ms":0,"type":"deploy","unit":"a","side":"BL","count":9}},{{"t_ms":3000,"type":"spell","unit":"b","target":"D0","count":2}},{{"t_ms":6000,"type":"hero_ability","unit":"c"}}]}}
Tips: 1 sisi (utamakan weak), troop utama dulu, hero sesudahnya, spell rusak ke def dekat jalur, rage/heal di PATH."""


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
    payload["army"] = [[s.name, s.kind, s.count] for s in army if s.ready and s.count > 0]
    if base.hidden_bottom:
        payload["hidden_bottom"] = 1  # sisi B* bisa tidak lengkap (tertutup bar troop)
    return payload


def build_messages(base: BaseAnalysis, army: list[ArmySlot], spawns: list[SpawnPoint]) -> list[dict]:
    data = json.dumps(build_payload(base, army, spawns), ensure_ascii=False, separators=(",", ":"))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": data},
    ]


def retry_message(errors: list[str]) -> dict:
    lines = "\n".join(f"- {e}" for e in errors[:10])
    return {"role": "user", "content": f"JSON tidak valid:\n{lines}\nKirim ulang JSON lengkap saja."}
