"""Data game (Clash of Clans wiki resmi, fandom) untuk alokasi lightning ke Air Defense.

BELUM DIVERIFIKASI DI LIVE (lihat config.LIGHTNING_AD_VERIFIED_LIVE). Angka dikutip persis
dari wikitext halaman (diambil lewat MediaWiki API halaman yang sama), akses 2026-12-04:

- Lightning Spell (Home Village), tabel "Level / Damage":
  https://clashofclans.fandom.com/wiki/Lightning_Spell  (subhalaman Lightning_Spell/Home_Village)
- Air Defense (Home Village), tabel "Level / Hitpoints / Town Hall Level Required":
  https://clashofclans.fandom.com/wiki/Air_Defense  (subhalaman Air_Defense/Home_Village)

Level AD maksimum per TH diturunkan dari kolom "Town Hall Level Required" halaman Air
Defense (level tertinggi yang syarat TH-nya <= TH itu): TH9 -> 7, TH10 -> 8, TH11 -> 9.

Katalog unit Home Village (UnitInfo, lookup_unit, ...) ada di strategy/catalog.py dan
di-re-export dari sini (sumber + tanggal akses di docstring catalog.py).
"""

from __future__ import annotations

import math
import re

from .catalog import (CATALOG_ACCESSED, CATALOG_SOURCE, CATALOG_VERIFIED_LIVE, CLAN_CASTLE,  # noqa: F401
                      DARK_TROOPS, ELIXIR_TROOPS, EVENT_TROOPS, HERO_PETS, HEROES, SIEGE_MACHINES,
                      SPELLS, SUPER_TROOPS, TROOPS, UNITS, UnitInfo, deploy_wave, is_defense_spell,
                      is_path_spell, lookup_unit, normalize_name)

SOURCE_ACCESSED = "2026-12-04"
LIGHTNING_SOURCE = "https://clashofclans.fandom.com/wiki/Lightning_Spell"
AIR_DEFENSE_SOURCE = "https://clashofclans.fandom.com/wiki/Air_Defense"

# Lightning Spell: level -> damage
LIGHTNING_DAMAGE: dict[int, int] = {
    1: 150, 2: 180, 3: 210, 4: 240, 5: 270, 6: 320, 7: 400,
    8: 480, 9: 560, 10: 600, 11: 640, 12: 680, 13: 720, 14: 760,
}

# Air Defense: level -> (hitpoints, Town Hall level required)
AIR_DEFENSE: dict[int, tuple[int, int]] = {
    1: (800, 4), 2: (850, 4), 3: (900, 5), 4: (950, 6), 5: (1000, 7), 6: (1050, 8),
    7: (1100, 9), 8: (1210, 10), 9: (1300, 11), 10: (1400, 12), 11: (1500, 13),
    12: (1650, 14), 13: (1750, 15), 14: (1850, 16), 15: (1950, 17), 16: (2050, 18),
    17: (2150, 19),
}

_TH_LEVEL_RE = re.compile(r"(\d+)\s*$")


def max_air_defense_level(th_level: int) -> int:
    """Level AD tertinggi yang bisa dibangun di TH `th_level`."""
    ok = [lvl for lvl, (_, th) in AIR_DEFENSE.items() if th <= th_level]
    if not ok:
        raise ValueError(f"TH{th_level} belum punya Air Defense")
    return max(ok)


def air_defense_hp(th_level: int) -> int:
    return AIR_DEFENSE[max_air_defense_level(th_level)][0]


def zaps_per_air_defense(th_level: int, lightning_level: int) -> int:
    """ceil(HP AD level maksimum TH / damage lightning level itu)."""
    return math.ceil(air_defense_hp(th_level) / LIGHTNING_DAMAGE[lightning_level])


def th_level_from_label(label: str | None) -> int | None:
    """Level TH dari label Detection bila vision menyertakannya (mis. "TownHall11",
    "TownHall_11"); label tanpa angka ("TownHall") -> None (tidak diketahui)."""
    if not label:
        return None
    m = _TH_LEVEL_RE.search(label)
    return int(m.group(1)) if m else None
