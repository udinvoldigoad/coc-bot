"""Fallback rule-based (dipakai kalau LLM gagal / timeout / JSON tetap invalid).

- Serang dari weak_side (kalau tidak ada spawn point yang bisa dipakai di sana: sisi
  dengan spawn point terbanyak).
- Siege + troop utama dulu, lalu clan castle, lalu hero; hero ability belakangan.
  Di antara troop: peran tank dari katalog (strategy/catalog.py, mis. yeti/pekka/golem)
  di gelombang awal, sisanya menyusul (urutan army dipertahankan).
- Troop disebar ke spawn point bersebelahan di sisi itu (sama seperti parser LLM:
  geometry.spread_targets, termasuk titik sintetis kalau spawn di sisi itu kurang); hero/siege/clan_castle 1 titik di tengah sisi.
- Spell: rage/haste/heal/clone ke titik jalur (PATH, config.RULE_PATH_SPELL_INDEX), spell
  PATH lain dari katalog (jump/invisibility/recall) serta spell tak dikenal di luar katalog
  (`unknown_spell_*`, dll) ke PATH config.RULE_CATALOG_PATH_INDEX, sisanya ke defense
  terdekat jalur spawn -> core, satu defense per spell; defense habis (atau tidak ada) -> core.
  Spell defense non-lightning tidak diarahkan ke AD yang akan hancur oleh lightning.
- Semua titik lolos safe-zone HUD (strategy/hud.py); note deterministik (strategy/notes.py);
  lightning ke Air Defense kalau terdeteksi.
- Diakhiri Action "end": executor berhenti mengirim aksi, BUKAN tombol Akhiri Serangan.
"""

from __future__ import annotations

from collections import Counter

from core.contracts import Action, ArmySlot, BaseAnalysis, BattlePlan, Point, Side, SpawnPoint

from . import config
from .catalog import deploy_wave, is_path_spell, lookup_unit
from .geometry import (centroid, core_target, defenses_by_path_distance, path_point, side_spawns_sorted,
                       spread_targets, usable_spawn_points)
from .hud import SafeZone
from .notes import (HERO_ABILITY_NOTE, deploy_notes, label_abbr, lightning_to_air_defense, single_note,
                    spell_note, zapped_air_defenses)

_DEPLOY_ORDER = ("siege", "troop", "clan_castle")


def pick_side(base: BaseAnalysis, spawns: list[SpawnPoint]) -> Side | None:
    if base.weak_side is not None and any(sp.side == base.weak_side for sp in spawns):
        return base.weak_side
    counts = Counter(sp.side for sp in spawns)
    return counts.most_common(1)[0][0] if counts else None


def rule_based_plan(base: BaseAnalysis, army: list[ArmySlot], reason: str = "") -> BattlePlan:
    prefix = f"fallback rule-based ({reason})" if reason else "rule-based"
    spawns = usable_spawn_points(base, army)
    side = pick_side(base, spawns)
    if side is None:
        return BattlePlan([Action(0, "end")], reasoning=f"{prefix}: tidak ada spawn point yang bisa dipakai")

    side_spawns = side_spawns_sorted(spawns, side)
    zone = SafeZone(base, army)
    mid = side_spawns[len(side_spawns) // 2].pos
    origin: Point = centroid(sp.pos for sp in side_spawns) or mid
    core_pt = core_target(base)
    core = core_pt or origin
    usable = [s for s in army if s.ready and s.count > 0]

    actions: list[Action] = []
    t = 0
    for kind in _DEPLOY_ORDER:
        group = [s for s in usable if s.kind == kind]
        if kind == "troop":
            group.sort(key=lambda s: deploy_wave(s.name))  # stabil: tank dulu, sisanya urutan army
        for slot in group:
            if kind not in config.SINGLE_POINT_KINDS:
                pts = zone.safe_pairs(spread_targets(side_spawns, slot.count, base, army), slot.name)
                notes = deploy_notes(slot.name, side, [n for _, n in pts])
                for j, ((sp, n), note) in enumerate(zip(pts, notes)):
                    actions.append(Action(t + j * config.SPREAD_STEP_MS, "deploy", slot.name, sp.pos, n, note))
                t += (len(pts) - 1) * config.SPREAD_STEP_MS
            else:
                pos = zone.safe_group([mid], side, slot.name)[0]
                actions.append(Action(t, "deploy", slot.name, pos, slot.count, single_note(slot.name, side)))
            t += config.RULE_STEP_MS

    heroes = [s for s in usable if s.kind == "hero"]
    t_hero = t + config.RULE_HERO_DELAY_MS if actions else 0
    for i, slot in enumerate(heroes):
        pos = zone.safe_group([mid], side, slot.name)[0]
        actions.append(Action(t_hero + i * config.RULE_STEP_MS, "deploy", slot.name, pos, 1,
                              single_note(slot.name, side)))
    for i, slot in enumerate(heroes):
        actions.append(Action(t_hero + i * config.RULE_STEP_MS + config.RULE_ABILITY_DELAY_MS,
                              "hero_ability", slot.name, note=HERO_ABILITY_NOTE))

    if actions:
        t_spell = config.RULE_SPELL_DELAY_MS
        defenses = defenses_by_path_distance(base, origin, core)
        doomed = zapped_air_defenses(base, army, origin, zone)
        spare = [d for d in defenses if all(d is not x for x in doomed)]
        used: list = []  # defense yang sudah jadi target spell (satu spell per defense)
        for slot in (s for s in usable if s.kind == "spell"):
            path_n = config.RULE_PATH_SPELL_INDEX.get(slot.name)
            if path_n is None and (is_path_spell(slot.name) or lookup_unit(slot.name) is None):
                path_n = config.RULE_CATALOG_PATH_INDEX
            if path_n is not None:
                pos, note = path_point(origin, core, path_n), spell_note(slot.name, f"PATH{path_n}")
            else:
                # lightning: AD yang akan di-zap dulu (notes.lightning_to_air_defense yang memutuskan)
                pool = (doomed + spare if doomed else defenses) if slot.name in config.LIGHTNING_UNITS else spare
                d = next((x for x in pool if all(x is not u for u in used)), None)
                if d is not None:
                    used.append(d)
                elif core_pt is None and pool:
                    d = pool[-1]  # tanpa core: tetap ke defense terakhir
                if d is not None:
                    pos, note = d.bbox.center, spell_note(slot.name, label_abbr(d.label))
                else:
                    pos, note = core, spell_note(slot.name, "core")
            pos = zone.safe_point(pos, slot.name)
            actions.append(Action(t_spell, "spell", slot.name, pos, slot.count, note))
            t_spell += config.RULE_STEP_MS

    actions.sort(key=lambda a: a.t_ms)
    actions = lightning_to_air_defense(actions, base, army, zone)
    end_t = actions[-1].t_ms if actions else 0
    actions.append(Action(end_t, "end"))
    return BattlePlan(actions, reasoning=f"{prefix}: serang dari {side.value}")
