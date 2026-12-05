"""Katalog Builder Base 2.0 (Desa Tukang) dari data statis APK 19.32.4.

Disalin (read-only) dari ekspor tabel APK `game_tables_builder_base.json`:
- 12 troop yang bisa diproduksi (`characters.csv`, VillageType=1, production_candidate).
  Unit turunan/non-deploy (BB Bat, BB Enraged Bat, BB Drop Ship Skeleton, BB Hog Rider,
  BB Zappy, BB MovingCannonSecondary) TIDAK masuk katalog.
- 2 hero (`heroes.csv`): ability charge 1..3 (ActiveAfterPlayerInput, ActivationCooldown 14000).
- 32 bangunan (`buildings.csv`, VillageType=1). Threat ground/air diturunkan dari
  GroundTargets/AirTargets (+ AltAirTargets/AltGroundTargets) dan besar damage/DPS.
- Active ability troop = ability ber-`ActiveAfterPlayerInput=TRUE` di special abilities.

`movement`, `preferred_target` = IsFlying / PreferedTargetBuilding APK. `role`,
`deploy_wave`, threat 0..3 dan override `ability_delay_ms` adalah heuristik strategi
(bukan field APK). Data BELUM diverifikasi live (`config.BB_DATA_VERIFIED_LIVE`).
"""

from __future__ import annotations

import logging
import re
from typing import Iterable

from core.contracts import ArmySlot

from . import config
from .contracts import BBBuildingInfo, BBUnitInfo

log = logging.getLogger(__name__)

_U = BBUnitInfo

# name, internal, en, id, kind, movement, preferred_target, role, active, ability, delay, wave, housing
BB_TROOPS: tuple[BBUnitInfo, ...] = (
    _U("raged_barbarian", "BB Raged Barbarian", "Raged Barbarian", "Orang Barbar Murka",
       "troop", "ground", "any", "swarm", False, None, None, 0, 4),
    _U("sneaky_archer", "BB Sneaky Archer", "Sneaky Archer", "Pemanah Licik",
       "troop", "ground", "any", "ranged_dps", False, None, None, 2, 3),
    _U("boxer_giant", "BB Boxer Giant", "Boxer Giant", "Raksasa Petinju",
       "troop", "ground", "defense", "tank", True, "Boxer Giant Block", 3500, 0, 18),
    _U("beta_minion", "BB Beta Minion", "Beta Minion", "Minion Beta",
       "troop", "air", "any", "air_dps", False, None, None, 2, 3),
    _U("bomber", "BB Bomber", "Bomber", "Pengebom",
       "troop", "ground", "wall", "wall_breaker", True, "Bomber Bouncing Bomb", None, 1, 12),
    _U("baby_dragon", "BB Baby Dragon", "Baby Dragon", "Bayi Naga",
       "troop", "air", "any", "air_dps", True, "Baby Dragon Flaming Sneeze", 3000, 2, 12),
    _U("cannon_cart", "BB Cannon Cart", "Cannon Cart", "Gerobak Meriam",
       "troop", "ground", "any", "ranged_dps", True, "Cannon Cart Mortar Mode", 4000, 2, 16),
    _U("night_witch", "BB Night Witch", "Night Witch", "Nenek Sihir Malam",
       "troop", "ground", "any", "ranged_dps", True, "Night Witch Bat Bomb", None, 2, 14),
    _U("drop_ship", "BB Drop Ship", "Drop Ship", "Kapal Drop",
       "troop", "air", "defense", "tank", True, "Drop Ship Bomb", 3000, 0, 15),
    _U("power_pekka", "BB Power PEKKA", "Power P.E.K.K.A", "P.E.K.K.A Perkasa",
       "troop", "ground", "any", "tank", True, "Power PEKKA Overcharge", 3500, 0, 22),
    _U("hog_glider", "BB Hog Glider", "Hog Glider", "Babi Layang",
       "troop", "air", "defense", "hybrid", False, None, None, 1, 12),
    _U("electrofire_wizard", "BB Electrofire Wizard", "Electrofire Wizard", "Penyihir Elektro-Api",
       "troop", "ground", "any", "ranged_dps", True, "Wizard Lightning Mode", None, 2, 14),
)

BB_HEROES: tuple[BBUnitInfo, ...] = (
    _U("battle_machine", "BB Battle Machine", "Battle Machine", "Mesin Pertempuran",
       "hero", "ground", "any", "hero", True, "Battle Machine Electric Hammer", None, 1, 25),
    _U("battle_copter", "BB Battle Copter", "Battle Copter", "Helikopter Tempur",
       "hero", "air", "any", "hero", True, "Battle Copter Dive", None, 1, 25),
)

BB_UNITS: tuple[BBUnitInfo, ...] = BB_TROOPS + BB_HEROES

_B = BBBuildingInfo

# name, internal, category, threat_ground, threat_air
BB_BUILDINGS: tuple[BBBuildingInfo, ...] = (
    _B("builder_hall", "BB Builder Hall", "core", 0, 0),
    _B("gold_storage", "BB Gold Storage", "resource", 0, 0),
    _B("elixir_storage", "BB Elixir Storage", "resource", 0, 0),
    _B("gold_mine", "BB Gold Mine", "resource", 0, 0),
    _B("elixir_collector", "BB Elixir Collector", "resource", 0, 0),
    _B("army_camp", "BB Army Camp", "support", 0, 0),
    _B("reinforcement_camp", "BB Reinforcement Camp", "support", 0, 0),
    _B("star_laboratory", "BB Star Laboratory", "support", 0, 0),
    _B("barracks", "BB Barracks", "support", 0, 0),
    _B("ottos_outpost", "BB OTTOs Outpost", "core", 0, 0),
    _B("healing_hut", "BB Healing Hut", "support", 0, 0),
    _B("bob_control", "BB BOB Control", "resource", 0, 0),
    _B("gem_mine", "BB Gem Mine", "resource", 0, 0),
    _B("clock_tower", "BB Clock Tower", "resource", 0, 0),
    _B("battle_machine_altar", "BB Battle Machine Altar", "support", 0, 0),
    _B("battle_copter_altar", "BB Battle Copter Altar", "support", 0, 0),
    _B("wall", "BB Wall", "support", 0, 0),
    _B("cannon", "BB Cannon", "anti_ground", 1, 0),            # ground, dmg 56+, range 850
    _B("archer_tower", "BB Archer Tower", "dual_defense", 1, 1),  # air+ground, DPS 40+
    _B("double_cannon", "BB Double Cannon", "anti_ground", 2, 0),
    _B("firecrackers", "BB Firecrackers", "anti_air", 0, 2),     # air only, range 900
    _B("crusher", "BB Crusher", "anti_ground", 3, 0),           # ground, dmg 440+ splash
    _B("hidden_tesla", "BB Hidden Tesla", "dual_defense", 1, 1),
    _B("guard_post", "BB Guard Post", "support", 1, 1),         # memunculkan troop penjaga
    _B("air_bombs", "BB Air Bombs", "anti_air", 0, 3),          # air only, dmg 270+ splash
    _B("multi_mortar", "BB Multi Mortar", "anti_ground", 2, 0),  # ground, range 1100
    _B("roaster", "BB Roaster", "dual_defense", 1, 2),          # air+ground, area api
    _B("giant_cannon", "BB Giant Cannon", "anti_ground", 3, 0),  # ground, dmg 205+ tembus
    _B("mega_tesla", "BB Mega Tesla", "dual_defense", 3, 3),    # air+ground, dmg 380+
    _B("lava_launcher", "BB Lava Launcher", "anti_ground", 3, 0),  # ground, range 1300
    _B("x_bow", "BB X-Bow", "dual_defense", 2, 2),              # ground, mode alt air
    _B("builders_hut", "BB Builders Hut", "support", 0, 0),
)

# ---------- Lookup ----------

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_name(name: str) -> str:
    """"BB Power PEKKA" / "Power P.E.K.K.A" / "GiantCannon" / "x-bow" -> snake_case tanpa prefix bb_."""
    s = name.strip().replace(".", "").replace("'", "")
    s = _CAMEL_RE.sub("_", s).lower()
    s = _NON_ALNUM_RE.sub("_", s).strip("_")
    for prefix in ("bb_", "tid_"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s


# Alias tambahan (TID APK, singkatan umum EN/ID).
_UNIT_ALIASES: dict[str, str] = {
    "barbarian": "raged_barbarian", "barbar": "raged_barbarian",
    "archer": "sneaky_archer", "pemanah": "sneaky_archer",
    "giant": "boxer_giant", "boxer": "boxer_giant", "ironfist_giant": "boxer_giant",
    "minion": "beta_minion", "toxic_minion": "beta_minion",
    "baby_dragon2": "baby_dragon", "baby_drag": "baby_dragon",
    "cart": "cannon_cart", "moving_cannon": "cannon_cart",
    "witch": "night_witch", "dark_witch": "night_witch",
    "dropship": "drop_ship", "balloon_carrier": "drop_ship",
    "pekka": "power_pekka", "super_charged_pekka": "power_pekka", "p_e_k_k_a": "power_pekka",
    "glider": "hog_glider",
    "electrofire": "electrofire_wizard", "ewiz": "electrofire_wizard", "wizard": "electrofire_wizard",
    "warmachine": "battle_machine", "war_machine": "battle_machine", "machine": "battle_machine",
    "bm": "battle_machine", "hero_battle_copter": "battle_copter", "copter": "battle_copter",
    "helikopter": "battle_copter",
}

_BUILDING_ALIASES: dict[str, str] = {
    "town_hall2": "builder_hall", "town_hall": "builder_hall", "bh": "builder_hall",
    "otto_outpost": "ottos_outpost", "otto": "ottos_outpost",
    "elixir_pump": "elixir_collector", "housing": "army_camp", "telescope": "star_laboratory",
    "barrack2": "barracks", "recovery_building": "healing_hut", "bob_unlock_building": "bob_control",
    "warmachine": "battle_machine_altar", "hero_battle_copter": "battle_copter_altar",
    "worker2_building": "builders_hut", "builder_hut": "builders_hut",
    "cannon2": "cannon", "archer_tower2": "archer_tower", "air_defense_small": "firecrackers",
    "firecracker": "firecrackers", "tesla_tower2": "hidden_tesla", "tesla": "hidden_tesla",
    "air_defense2": "air_bombs", "air_bomb": "air_bombs", "flamer": "roaster",
    "mortar": "multi_mortar", "xbow": "x_bow", "xbow2": "x_bow", "lava": "lava_launcher",
    "megatesla": "mega_tesla",
}


def _index(items: Iterable, aliases: dict[str, str], extra) -> dict:
    by_name = {u.name: u for u in items}
    idx: dict[str, object] = {}
    for u in by_name.values():
        for key in (u.name, u.internal_name, *extra(u)):
            idx.setdefault(normalize_name(key), u)
    for alias, target in aliases.items():
        idx.setdefault(normalize_name(alias), by_name[target])
    return idx


_UNIT_INDEX: dict[str, BBUnitInfo] = _index(BB_UNITS, _UNIT_ALIASES,
                                             lambda u: (u.display_en, u.display_id))  # type: ignore[assignment]
_BUILDING_INDEX: dict[str, BBBuildingInfo] = _index(BB_BUILDINGS, _BUILDING_ALIASES,
                                                     lambda b: ())  # type: ignore[assignment]

_warned_unverified = False


def _warn_unverified() -> None:
    global _warned_unverified
    if not config.BB_DATA_VERIFIED_LIVE and not _warned_unverified:
        _warned_unverified = True
        log.warning("katalog Builder Base dari APK %s belum diverifikasi live", config.BB_SOURCE_APK_VERSION)


def lookup_bb_unit(name: str | None) -> BBUnitInfo | None:
    """Troop/hero BB dari snake_case, nama internal APK, nama EN/ID, atau alias; else None."""
    if not isinstance(name, str) or not name.strip():
        return None
    _warn_unverified()
    key = normalize_name(name)
    found = _UNIT_INDEX.get(key)
    if found is None:
        base_key = re.sub(r"_\d+$", "", key)
        if base_key != key:
            found = _UNIT_INDEX.get(base_key)
    return found


def lookup_bb_building(name: str | None) -> BBBuildingInfo | None:
    """Bangunan BB dari snake_case, nama internal APK, label CamelCase vision, atau alias; else None."""
    if not isinstance(name, str) or not name.strip():
        return None
    _warn_unverified()
    return _BUILDING_INDEX.get(normalize_name(name))


def is_unknown_hero(name: str) -> bool:
    return name.startswith("unknown_hero")


def is_unknown_troop(name: str) -> bool:
    return name.startswith("unknown_troop")


def has_active_ability(name: str) -> bool:
    """True kalau unit punya ability yang dipicu re-tap slot (hero BB selalu; unknown_hero juga)."""
    if is_unknown_hero(name):
        return True
    info = lookup_bb_unit(name)
    return info is not None and info.has_active_ability


def bb_deploy_wave(name: str) -> int:
    """0 = tank/opener/unknown_troop, 1 = wall_breaker/hero, 2 = dps."""
    info = lookup_bb_unit(name)
    if info is not None:
        return info.deploy_wave
    if is_unknown_troop(name):
        return 0
    return 1 if is_unknown_hero(name) else 2


def ability_delay_ms(name: str) -> int:
    """Jeda deploy -> aktivasi ability troop (override katalog atau default config)."""
    info = lookup_bb_unit(name)
    if info is not None and info.ability_delay_ms is not None:
        return info.ability_delay_ms
    return config.BB_TROOP_ABILITY_DEFAULT_DELAY_MS


def army_movement_weights(army: list[ArmySlot]) -> dict[str, int]:
    """Bobot housing space ground vs air dari slot ready (unit tak dikenal diabaikan)."""
    w = {"ground": 0, "air": 0}
    for s in army:
        if not s.ready or s.count <= 0:
            continue
        info = lookup_bb_unit(s.name)
        if info is None:
            continue
        w[info.movement] += max(1, info.housing_space) * (s.count if info.kind == "troop" else 1)
    return w


def is_air_army(army: list[ArmySlot]) -> bool:
    """True kalau bobot unit udara (housing x count) lebih besar dari ground."""
    w = army_movement_weights(army)
    return w["air"] > w["ground"]
