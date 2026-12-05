"""Katalog unit Home Village Clash of Clans (troop, spell, hero, siege, pet, clan castle).

Dipakai strategy untuk peran unit (urutan deploy, routing spell, info ringkas di prompt).
Di-re-export dari strategy/game_data.py.

SUMBER (akses 2026-12-05):
- Clash of Clans Wiki (fandom): https://clashofclans.fandom.com/wiki/Troops ,
  /wiki/Spells , /wiki/Heroes , /wiki/Siege_Machines , /wiki/Hero_Pets , dan halaman
  per unit (mis. /wiki/Yeti). Untuk unit baru (Thrower, Furnace, Druid, Root Rider,
  Apprentice Warden, Revive, Ice Block, Overgrowth, Sneezy, Greedy Raven, Troop Launcher)
  angka/keberadaan diambil dari ringkasan pencarian web yang mengutip wiki fandom +
  situs komunitas (clash.ninja, 1337wiki), BUKAN dari tabel wikitext langsung.
- Atribut kualitatif (role, movement, target_preference) = deskripsi unit di wiki
  ("Preferred Target", "Movement Type"), diringkas ke kosakata di bawah.

STATUS: SEMUA ANGKA BELUM DIVERIFIKASI DI LIVE (REVIEWER.md bagian 1). housing_space
klasik (troop sebelum 2023) dikenal luas; unit yang lebih ragu diberi `note` berisi
"BELUM DIVERIFIKASI". Atribut yang tidak yakin = None + note, bukan tebakan.
Sengaja TIDAK dimasukkan (hanya disebut sumber sekunder, belum terkonfirmasi):
Totem Spell, Super Yeti, Sky Wagon.

Kosakata:
- kind              : "troop" | "spell" | "hero" | "siege" | "pet" | "clan_castle"
                      (troop/spell/hero/siege/clan_castle = core.contracts.UnitKind)
- category          : troop -> "elixir" | "dark_elixir" | "super" | "event";
                      selain troop = kind
- role              : "tank" | "tank_damage" | "damage" | "wall_breaker" | "support" | None
- movement          : "ground" | "air" | None (spell / tidak diketahui)
- target_preference : "any" (bangunan terdekat) | "defense" | "resource" | "wall" |
                      "air_defense" | "town_hall" | None (tidak diketahui / tidak relevan)
- spell_target      : spell saja: "defense" (dilempar ke defense) | "path" (jalur pasukan) | None
- housing_space     : ruang army camp / spell factory; None = tidak memakai housing troop
                      (hero, pet, siege [slot siege terpisah], clan castle) atau tidak yakin.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import config

CATALOG_SOURCE = "Clash of Clans Wiki (clashofclans.fandom.com) + ringkasan pencarian web"
CATALOG_ACCESSED = "2026-12-05"
CATALOG_VERIFIED_LIVE = False

_UNVERIFIED = "BELUM DIVERIFIKASI (sumber sekunder)"


@dataclass(frozen=True)
class UnitInfo:
    name: str                       # id snake_case, sama dengan ArmySlot.name dari vision
    kind: str
    role: str | None
    movement: str | None
    target_preference: str | None
    spell_target: str | None
    deployable: bool
    housing_space: int | None
    aliases: tuple[str, ...] = ()
    category: str = ""
    note: str = ""


def _t(name, cat, housing, role, movement, target, aliases=(), note=""):
    return UnitInfo(name, "troop", role, movement, target, None, True, housing, tuple(aliases), cat, note)


def _s(name, housing, spell_target, aliases=(), note=""):
    return UnitInfo(name, "spell", None, None, None, spell_target, True, housing,
                    (*aliases, f"{name}_spell"), "spell", note)


def _h(name, role, movement, target, aliases=(), note=""):
    return UnitInfo(name, "hero", role, movement, target, None, True, None, tuple(aliases), "hero",
                    note or "hero tidak memakai housing troop")


def _g(name, role, movement, target, aliases=(), note=""):
    return UnitInfo(name, "siege", role, movement, target, None, True, None, tuple(aliases), "siege",
                    note or "slot siege terpisah (1), bukan housing troop")


def _p(name, movement, target=None, aliases=(), note=""):
    return UnitInfo(name, "pet", None, movement, target, None, False, None, tuple(aliases), "pet",
                    note or "pet ikut hero, tidak di-deploy sendiri")


# ---------- Troops ----------

ELIXIR_TROOPS: tuple[UnitInfo, ...] = (
    _t("barbarian", "elixir", 1, "damage", "ground", "any", ("barb",)),
    _t("archer", "elixir", 1, "damage", "ground", "any"),
    _t("giant", "elixir", 5, "tank", "ground", "defense"),
    _t("goblin", "elixir", 1, "damage", "ground", "resource"),
    _t("wall_breaker", "elixir", 2, "wall_breaker", "ground", "wall", ("wb",)),
    _t("balloon", "elixir", 5, "damage", "air", "defense", ("loon",)),
    _t("wizard", "elixir", 4, "damage", "ground", "any", ("wiz",)),
    _t("healer", "elixir", 14, "support", "air", None,
       note="menyembuhkan troop darat, tidak menyerang bangunan"),
    _t("dragon", "elixir", 20, "damage", "air", "any", ("drag",)),
    _t("pekka", "elixir", 25, "tank_damage", "ground", "any", ("p_e_k_k_a",)),
    _t("baby_dragon", "elixir", 10, "damage", "air", "any", ("baby_drag",)),
    _t("miner", "elixir", 6, "damage", "ground", "any", note="bergerak di bawah tanah"),
    _t("electro_dragon", "elixir", 30, "damage", "air", "any", ("edrag", "e_drag")),
    # Yeti: troop Elixir permanen (TH12), bukan event; housing 18 (wiki /wiki/Yeti).
    _t("yeti", "elixir", 18, "tank_damage", "ground", "any",
       note="tank/damage darat; deploy tersebar 3-5 titik di gelombang awal"),
    _t("dragon_rider", "elixir", 25, "damage", "air", "defense"),
    _t("electro_titan", "elixir", 32, "tank_damage", "ground", "any", ("etitan", "e_titan")),
    _t("root_rider", "elixir", 20, "tank_damage", "ground", "defense"),
    _t("thrower", "elixir", 16, "damage", "ground", None, note=f"housing {_UNVERIFIED}; target tidak yakin"),
)

DARK_TROOPS: tuple[UnitInfo, ...] = (
    _t("minion", "dark_elixir", 2, "damage", "air", "any"),
    _t("hog_rider", "dark_elixir", 5, "damage", "ground", "defense", ("hog", "hogs")),
    _t("valkyrie", "dark_elixir", 8, "damage", "ground", "any", ("valk",)),
    _t("golem", "dark_elixir", 30, "tank", "ground", "defense"),
    _t("witch", "dark_elixir", 12, "damage", "ground", "any", note="memanggil skeleton"),
    _t("lava_hound", "dark_elixir", 30, "tank", "air", "air_defense", ("hound", "lava")),
    _t("bowler", "dark_elixir", 6, "damage", "ground", "any"),
    _t("ice_golem", "dark_elixir", 15, "tank", "ground", "defense"),
    _t("headhunter", "dark_elixir", 6, "damage", "ground", None, note="mengincar hero musuh"),
    _t("apprentice_warden", "dark_elixir", 20, "support", "ground", None, ("app_warden",),
       note=f"housing {_UNVERIFIED}; target tidak yakin"),
    _t("druid", "dark_elixir", 16, "support", "ground", None,
       note=f"housing {_UNVERIFIED}; target tidak yakin"),
    _t("furnace", "dark_elixir", 18, "support", "ground", None,
       note=f"housing {_UNVERIFIED}; memanggil firemite, target tidak yakin"),
)

SUPER_TROOPS: tuple[UnitInfo, ...] = (
    _t("super_barbarian", "super", 5, "damage", "ground", "any"),
    _t("super_archer", "super", 12, "damage", "ground", "any"),
    _t("super_giant", "super", 10, "tank", "ground", "defense"),
    _t("sneaky_goblin", "super", 3, "damage", "ground", "resource"),
    _t("super_wall_breaker", "super", 8, "wall_breaker", "ground", "wall"),
    _t("rocket_balloon", "super", 8, "damage", "air", "defense"),
    _t("super_wizard", "super", 10, "damage", "ground", "any"),
    _t("super_dragon", "super", 40, "damage", "air", "any"),
    _t("inferno_dragon", "super", 15, "damage", "air", "any"),
    _t("super_minion", "super", 12, "damage", "air", "any"),
    _t("super_valkyrie", "super", 20, "damage", "ground", "any"),
    _t("super_witch", "super", 40, "damage", "ground", "any"),
    _t("ice_hound", "super", 40, "tank", "air", "air_defense"),
    _t("super_bowler", "super", 30, "damage", "ground", "any"),
    _t("super_miner", "super", 24, "damage", "ground", "any"),
    _t("super_hog_rider", "super", 12, "damage", "ground", "defense"),
)

# Troop event/sementara: housing dari APK 19.32.4 (characters.csv) bila ada, selain itu None.
EVENT_TROOPS: tuple[UnitInfo, ...] = (
    _t("ice_wizard", "event", 4, "damage", "ground", "any", note="event; housing APK 19.32.4"),
    _t("battle_ram", "event", 4, None, "ground", None, note=f"event; housing APK 19.32.4; role/target {_UNVERIFIED}"),
    _t("pumpkin_barbarian", "event", None, "damage", "ground", "any", note=f"event; housing {_UNVERIFIED}"),
    _t("giant_skeleton", "event", 20, "tank", "ground", "defense", note="event; housing APK 19.32.4"),
    _t("royal_ghost", "event", 8, "damage", "ground", "any", note="event; housing APK 19.32.4"),
    _t("party_wizard", "event", 4, "damage", "ground", "any", note="event; housing APK 19.32.4"),
    _t("skeleton_barrel", "event", 5, "damage", "air", "any", note="event; housing/target APK 19.32.4"),
)

# ---------- Spells ----------
# spell_target konsisten dengan strategy/config.py: lightning/freeze -> defense,
# rage/haste/heal/clone -> path (config.PATH_TARGET_SPELLS).

SPELLS: tuple[UnitInfo, ...] = (
    _s("lightning", 1, "defense", ("zap",)),
    _s("heal", 2, "path", ("healing", "healing_spell")),
    _s("rage", 2, "path"),
    _s("jump", 2, "path"),
    _s("freeze", 1, "defense"),
    _s("clone", 3, "path"),
    _s("invisibility", 1, "path", ("invis",)),
    _s("recall", 2, "path"),
    _s("revive", 2, None, note=f"dilempar ke hero yang tumbang; housing {_UNVERIFIED}"),
    _s("overgrowth", 2, "defense", note=f"housing {_UNVERIFIED}"),
    # Poison hanya merusak pasukan/CC musuh, bukan bangunan (APK 19.32.4 spells.csv) -> jalur.
    _s("poison", 1, "path"),
    _s("earthquake", 1, "defense", ("eq", "quake")),
    _s("haste", 1, "path"),
    _s("skeleton", 1, "defense", ("skelly", "skeletons")),
    _s("bat", 1, "defense", ("bats",)),
    _s("ice_block", 1, None, note=f"melindungi troop sendiri; housing {_UNVERIFIED}"),
)

# ---------- Heroes ----------

HEROES: tuple[UnitInfo, ...] = (
    _h("barbarian_king", "tank_damage", "ground", "any", ("king", "bk")),
    _h("archer_queen", "damage", "ground", "any", ("queen", "aq")),
    _h("grand_warden", "support", "ground", None, ("warden", "gw"),
       note="hero tidak memakai housing troop; bisa mode udara, mengikuti pasukan"),
    _h("royal_champion", "damage", "ground", "defense", ("champion", "rc")),
    _h("minion_prince", "damage", "air", None, ("prince", "mp"),
       note=f"hero tidak memakai housing troop; target {_UNVERIFIED}"),
)

# ---------- Siege Machines ----------

SIEGE_MACHINES: tuple[UnitInfo, ...] = (
    _g("wall_wrecker", "tank", "ground", "town_hall", ("ww",)),
    _g("battle_blimp", "support", "air", "town_hall", ("blimp",)),
    _g("stone_slammer", "damage", "air", "defense", ("slammer",)),
    _g("siege_barracks", "support", "ground", None, ("barracks",),
       note="slot siege terpisah (1); diam, memunculkan troop"),
    _g("log_launcher", "damage", "ground", "town_hall", ("log",)),
    _g("flame_flinger", "damage", "ground", None, ("flinger",),
       note="slot siege terpisah (1); target tidak yakin"),
    _g("battle_drill", "damage", "ground", "defense", ("drill",)),
    _g("troop_launcher", "support", "ground", None, ("launcher",),
       note=f"slot siege terpisah (1); {_UNVERIFIED}"),
)

# ---------- Hero Pets (deployable=False) ----------

HERO_PETS: tuple[UnitInfo, ...] = (
    _p("lassi", "ground", aliases=("l_a_s_s_i",)),
    _p("electro_owl", "air"),
    _p("mighty_yak", "ground", aliases=("yak",)),
    _p("unicorn", "ground"),  # pets.csv IsFlying=FALSE (APK 19.32.4)
    _p("frosty", "ground"),
    _p("diggy", "ground"),
    _p("poison_lizard", "ground"),
    _p("phoenix", "air"),
    _p("spirit_fox", "ground"),
    _p("angry_jelly", "air"),
    _p("sneezy", "air", note=f"pet ikut hero; {_UNVERIFIED}"),
    _p("greedy_raven", "air", "resource", note=f"pet ikut hero; {_UNVERIFIED}"),
)

CLAN_CASTLE: tuple[UnitInfo, ...] = (
    UnitInfo("clan_castle", "clan_castle", None, None, None, None, True, None, ("cc",), "clan_castle",
             "isi pasukan kiriman clan; bukan housing army sendiri"),
)

TROOPS: tuple[UnitInfo, ...] = ELIXIR_TROOPS + DARK_TROOPS + SUPER_TROOPS + EVENT_TROOPS
UNITS: tuple[UnitInfo, ...] = TROOPS + SPELLS + HEROES + SIEGE_MACHINES + HERO_PETS + CLAN_CASTLE

# ---------- Lookup ----------

_SEP_RE = re.compile(r"[\s\-]+")
_DROP_RE = re.compile(r"[.'\u2019]")


def normalize_name(name: str) -> str:
    """'P.E.K.K.A' -> 'pekka', 'Wall Breaker' / 'wall-breaker' -> 'wall_breaker'."""
    s = _DROP_RE.sub("", name.strip().lower())
    s = _SEP_RE.sub("_", s)
    return re.sub(r"_+", "_", s).strip("_")


def _keys(unit: UnitInfo) -> list[str]:
    return [normalize_name(n) for n in (unit.name, *unit.aliases)]


def _build_index() -> dict[str, UnitInfo]:
    index: dict[str, UnitInfo] = {}
    for unit in UNITS:
        for k in _keys(unit):
            for key in {k, k.replace("_", "")}:
                other = index.get(key)
                if other is not None and other is not unit:
                    raise ValueError(f"nama/alias {key!r} dobel: {other.name} vs {unit.name}")
                index[key] = unit
    return index


_INDEX = _build_index()


def lookup_unit(name: str | None) -> UnitInfo | None:
    """UnitInfo untuk nama/alias apa pun (tahan kapital, spasi, tanda hubung, titik);
    None kalau tidak dikenal."""
    if not name or not isinstance(name, str):
        return None
    key = normalize_name(name)
    for k in (key, key.replace("_", "")):
        if k in _INDEX:
            return _INDEX[k]
    if key.endswith("_spell"):
        return lookup_unit(key[: -len("_spell")])
    return None


# ---------- Helper untuk strategy ----------

def _spell_target(name: str) -> str | None:
    u = lookup_unit(name)
    return u.spell_target if u is not None and u.kind == "spell" else None


def is_path_spell(name: str) -> bool:
    """Spell ke jalur pasukan (PATH): config.PATH_TARGET_SPELLS (aturan tetap) + spell
    katalog dengan spell_target "path" (jump/invisibility/recall)."""
    return name in config.PATH_TARGET_SPELLS or _spell_target(name) == "path"


def is_defense_spell(name: str) -> bool:
    """Spell ke defense: config.DEFENSE_TARGET_SPELLS + LIGHTNING_UNITS + katalog "defense".
    Spell PATH di config tidak pernah dianggap defense."""
    if name in config.PATH_TARGET_SPELLS:
        return False
    return (name in config.DEFENSE_TARGET_SPELLS or name in config.LIGHTNING_UNITS
            or _spell_target(name) == "defense")


EARLY_WAVE_ROLES: frozenset[str] = frozenset({"tank", "tank_damage"})


def deploy_wave(name: str) -> int:
    """0 = gelombang awal (troop tank, mis. yeti/pekka/golem), 1 = sisanya / tidak dikenal."""
    u = lookup_unit(name)
    return 0 if u is not None and u.role in EARLY_WAVE_ROLES else 1
