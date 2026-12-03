"""Prompt LLM: base + army -> pesan chat. Output diminta JSON (tanpa response_format)."""

from __future__ import annotations

import json

from core.contracts import ArmySlot, BaseAnalysis, SpawnPoint

from . import config

SYSTEM_PROMPT = f"""Kamu perencana serangan Clash of Clans. Susun battle timeline dari data base dan army.

ATURAN KERAS:
- Jawab HANYA satu objek JSON, tanpa teks lain, tanpa markdown.
- JANGAN menulis koordinat. Pakai id yang diberikan.
- deploy: "spawn_id" WAJIB salah satu id di "spawn_points". Spawn point lain tidak ada / tertutup.
- spell: "target" WAJIB salah satu: "TH", "CORE", "D<i>" (indeks di "defenses"),
  atau "PATH1".."PATH{config.PATH_SEGMENTS - 1}" = titik k/{config.PATH_SEGMENTS} jalan dari spawn point
  sisi serang utama (sisi yang paling banyak dipakai deploy) menuju core.
  PATH hanya untuk spell {sorted(config.PATH_TARGET_SPELLS)}.
- Hanya pakai unit dengan ready=true. Total count per unit <= count di army.
- type spell untuk kind spell; type deploy untuk troop/siege/hero/clan_castle.
- hero_ability hanya untuk hero yang sudah di-deploy lebih dulu (t_ms lebih kecil).
- t_ms = milidetik sejak awal battle, integer >= 0, tidak menurun.

FORMAT:
{{"reasoning": "alasan singkat",
  "actions": [
    {{"t_ms": 0, "type": "deploy", "unit": "<nama>", "spawn_id": <id>, "count": <n>, "note": "..."}},
    {{"t_ms": 3000, "type": "spell", "unit": "<nama>", "target": "D0", "count": 1, "note": "..."}},
    {{"t_ms": 6000, "type": "hero_ability", "unit": "<nama hero>"}},
    {{"t_ms": 7000, "type": "wait"}}
  ]}}

Tips: serang dari satu sisi (utamakan weak_side), troop utama dulu, hero setelah troop utama,
spell rusak (lightning dll) ke defense dekat jalur, rage/heal di PATH, freeze ke defense berbahaya."""


def build_payload(base: BaseAnalysis, army: list[ArmySlot], spawns: list[SpawnPoint]) -> dict:
    w, h = base.screen_size
    payload = {
        "screen_size": [w, h],
        "weak_side": base.weak_side.value if base.weak_side else None,
        "town_hall": _det(base.town_hall) if base.town_hall else None,
        "core_center": list(base.core_center) if base.core_center else None,
        "defenses": [{"id": f"D{i}", **_det(d)} for i, d in enumerate(base.defenses)],
        "spawn_points": [{"id": sp.id, "side": sp.side.value, "pos": list(sp.pos)} for sp in spawns],
        "loot": {"gold": base.loot.gold, "elixir": base.loot.elixir, "dark_elixir": base.loot.dark_elixir},
        "army": [
            {"unit": s.name, "kind": s.kind, "count": s.count, "ready": s.ready}
            for s in army
        ],
    }
    if base.hidden_bottom:
        payload["catatan"] = (
            "hidden_bottom=true: ujung bawah base tertutup bar troop. Defense/spawn point di "
            "sisi BOTTOM_* mungkin tidak terdeteksi lengkap; spawn point yang tertutup sudah dibuang."
        )
    return payload


def _det(d) -> dict:
    return {"label": d.label, "center": list(d.bbox.center), "conf": round(d.confidence, 2)}


def build_messages(base: BaseAnalysis, army: list[ArmySlot], spawns: list[SpawnPoint]) -> list[dict]:
    data = json.dumps(build_payload(base, army, spawns), ensure_ascii=False)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Data base dan army:\n{data}\n\nBalas JSON saja."},
    ]


def retry_message(errors: list[str]) -> dict:
    lines = "\n".join(f"- {e}" for e in errors[:15])
    return {
        "role": "user",
        "content": f"JSON kamu tidak valid:\n{lines}\nPerbaiki dan kirim ulang JSON lengkap saja.",
    }
