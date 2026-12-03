"""Prompt LLM: base + army -> pesan chat. Output diminta JSON (tanpa response_format).

Payload ringkas: hanya field yang dipakai LLM (tanpa confidence, loot, slot_pos,
unit yang tidak ready), JSON tanpa spasi.
"""

from __future__ import annotations

import json

from core.contracts import ArmySlot, BaseAnalysis, SpawnPoint

from . import config

_PATH_MAX = config.PATH_SEGMENTS - 1

SYSTEM_PROMPT = f"""Perencana serangan Clash of Clans. Balas HANYA satu objek JSON, tanpa markdown.
Aturan:
- Jangan tulis koordinat; pakai id.
- deploy: spawn_id dari "spawns". Untuk troop/siege/hero/clan_castle.
- spell: target "TH" | "CORE" | "D<i>" (defenses) | "PATH1".."PATH{_PATH_MAX}" (k/{config.PATH_SEGMENTS} jalan dari spawn sisi serang utama ke core; hanya {"/".join(sorted(config.PATH_TARGET_SPELLS))}).
- Total count per unit <= count di "army".
- hero_ability hanya setelah hero itu di-deploy.
- t_ms integer ms sejak awal battle, tidak menurun. Tidak perlu action end.
- note maks {config.NOTE_MAX_WORDS} kata, reasoning maks 2 kalimat.
Format:
{{"reasoning":"...","actions":[{{"t_ms":0,"type":"deploy","unit":"x","spawn_id":0,"count":1,"note":"..."}},{{"t_ms":3000,"type":"spell","unit":"y","target":"D0","count":1}},{{"t_ms":6000,"type":"hero_ability","unit":"z"}}]}}
Tips: satu sisi (utamakan weak_side), troop utama dulu, hero sesudahnya, spell rusak ke defense dekat jalur, rage/heal di PATH."""


def build_payload(base: BaseAnalysis, army: list[ArmySlot], spawns: list[SpawnPoint]) -> dict:
    payload: dict = {
        "weak_side": base.weak_side.value if base.weak_side else None,
        "th": list(base.town_hall.bbox.center) if base.town_hall else None,
        "core": list(base.core_center) if base.core_center else None,
        "defenses": [[f"D{i}", d.label, *d.bbox.center] for i, d in enumerate(base.defenses)],
        "spawns": [[sp.id, sp.side.value, *sp.pos] for sp in spawns],
        "army": [[s.name, s.kind, s.count] for s in army if s.ready and s.count > 0],
        "cols": {"defenses": ["id", "label", "x", "y"], "spawns": ["id", "side", "x", "y"],
                 "army": ["unit", "kind", "count"]},
    }
    if base.hidden_bottom:
        payload["hidden_bottom"] = "ujung bawah tertutup bar troop; data sisi BOTTOM_* bisa tidak lengkap"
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
