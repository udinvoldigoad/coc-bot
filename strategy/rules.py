"""Fallback rule-based (dipakai kalau LLM gagal / timeout / JSON tetap invalid).

- Serang dari weak_side (kalau tidak ada spawn point yang bisa dipakai di sana: sisi
  dengan spawn point terbanyak).
- Siege + troop utama dulu, lalu clan castle, lalu hero; hero ability belakangan.
- Spell: rage/heal ke titik jalur (PATH), sisanya ke defense terdekat jalur
  spawn -> core (kalau tidak ada defense: ke core).
- Diakhiri Action "end": executor berhenti mengirim aksi, BUKAN tombol Akhiri Serangan.
"""

from __future__ import annotations

from collections import Counter

from core.contracts import Action, ArmySlot, BaseAnalysis, BattlePlan, Point, Side, SpawnPoint

from . import config
from .geometry import centroid, core_target, defenses_by_path_distance, path_point, usable_spawn_points

_DEPLOY_ORDER = ("siege", "troop", "clan_castle")


def pick_side(base: BaseAnalysis, spawns: list[SpawnPoint]) -> Side | None:
    if base.weak_side is not None and any(sp.side == base.weak_side for sp in spawns):
        return base.weak_side
    counts = Counter(sp.side for sp in spawns)
    return counts.most_common(1)[0][0] if counts else None


def _split(count: int, parts: int) -> list[int]:
    q, r = divmod(count, parts)
    return [q + (1 if i < r else 0) for i in range(parts) if q + (1 if i < r else 0) > 0]


def rule_based_plan(base: BaseAnalysis, army: list[ArmySlot], reason: str = "") -> BattlePlan:
    prefix = f"fallback rule-based ({reason})" if reason else "rule-based"
    spawns = usable_spawn_points(base, army)
    side = pick_side(base, spawns)
    if side is None:
        return BattlePlan([Action(0, "end")], reasoning=f"{prefix}: tidak ada spawn point yang bisa dipakai")

    side_spawns = [sp for sp in spawns if sp.side == side]
    mid = side_spawns[len(side_spawns) // 2].pos
    origin: Point = centroid(sp.pos for sp in side_spawns) or mid
    core = core_target(base) or origin
    usable = [s for s in army if s.ready and s.count > 0]

    actions: list[Action] = []
    t = 0
    for kind in _DEPLOY_ORDER:
        for slot in (s for s in usable if s.kind == kind):
            if kind == "troop":
                for sp, n in zip(side_spawns, _split(slot.count, len(side_spawns))):
                    actions.append(Action(t, "deploy", slot.name, sp.pos, n, f"troop di {side.value}"))
            else:
                actions.append(Action(t, "deploy", slot.name, mid, slot.count, f"{kind} di {side.value}"))
            t += config.RULE_STEP_MS

    heroes = [s for s in usable if s.kind == "hero"]
    t_hero = t + config.RULE_HERO_DELAY_MS if actions else 0
    for i, slot in enumerate(heroes):
        actions.append(Action(t_hero + i * config.RULE_STEP_MS, "deploy", slot.name, mid, 1, "hero setelah troop utama"))
    for i, slot in enumerate(heroes):
        actions.append(Action(t_hero + i * config.RULE_STEP_MS + config.RULE_ABILITY_DELAY_MS,
                              "hero_ability", slot.name, note="ability hero"))

    if actions:
        t_spell = config.RULE_SPELL_DELAY_MS
        defenses = defenses_by_path_distance(base, origin, core)
        d_idx = 0
        for slot in (s for s in usable if s.kind == "spell"):
            path_n = config.RULE_PATH_SPELL_INDEX.get(slot.name)
            if path_n is not None:
                pos, note = path_point(origin, core, path_n), f"{slot.name} di PATH{path_n}"
            elif defenses:
                d = defenses[min(d_idx, len(defenses) - 1)]
                d_idx += 1
                pos, note = d.bbox.center, f"{slot.name} ke {d.label} dekat jalur"
            else:
                pos, note = core, f"{slot.name} ke core"
            actions.append(Action(t_spell, "spell", slot.name, pos, slot.count, note))
            t_spell += config.RULE_STEP_MS

    actions.sort(key=lambda a: a.t_ms)
    end_t = actions[-1].t_ms if actions else 0
    actions.append(Action(end_t, "end"))
    return BattlePlan(actions, reasoning=f"{prefix}: serang dari {side.value}")
