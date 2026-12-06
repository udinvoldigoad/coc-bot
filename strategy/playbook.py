"""Playbook taktik pro-player yang ringkas (Home Village & Builder Base 2.0).

`select_pro_playbook` memilih HANYA doktrin yang relevan dengan unit/spell/defense di
battle ini, lalu memotong hasil ke `max_chars` (default 320) supaya prompt tetap pendek
dan latensi LLM terjaga. Deterministik: input sama -> teks sama.

Doktrin HV (arketipe pro): Zap-Air (Zap-Dragon/Lavaloon), Ground Smash (GoWiPe/Yeti
Smash/Hybrid), Queen Walk, plus aturan umum funnel. Doktrin BB 2.0: push sinergis tank+hero+
cannon_cart+sneaky_archer di sisi BH jauh dari Crusher, Baby Dragon flank jauh dari anti-udara,
toggle Cannon Cart Mortar<->Wheels berpasangan, ability troop >= 4s setelah semua deploy, Stage 2.
Beberapa camp Baby Dragon (`baby_dragon`, `baby_dragon_2`) diingatkan agar disebar berjauhan
(Tantrum aktif, tidak mati bersama 1 splash Air Bombs).
"""

from __future__ import annotations

import re
from typing import Iterable, Literal

from core.contracts import ArmySlot, BaseAnalysis

PLAYBOOK_MAX_CHARS = 320

# ---------- Kelompok unit (nama snake_case) ----------

AIR_MAIN = frozenset({"dragon", "electro_dragon", "balloon", "lava_hound", "dragon_rider", "baby_dragon",
                      "minion", "headhunter"})
ZAP_SPELLS = frozenset({"lightning", "earthquake"})
GROUND_TANKS = frozenset({"yeti", "pekka", "golem", "giant", "super_giant", "ice_golem", "electro_titan",
                          "root_rider", "druid"})
GROUND_SUPPORT = frozenset({"wall_breaker", "super_wall_breaker", "healer", "miner", "hog_rider", "wizard",
                            "super_wizard", "bowler", "valkyrie", "super_valkyrie", "witch"})
WALL_BREAKERS = frozenset({"wall_breaker", "super_wall_breaker"})
HEROES = frozenset({"barbarian_king", "archer_queen", "grand_warden", "royal_champion", "minion_prince"})

BB_TANKS = frozenset({"boxer_giant", "battle_machine", "power_pekka", "electrofire_wizard", "hog_glider"})
BB_AIR = frozenset({"baby_dragon", "beta_minion", "night_witch", "drop_ship", "battle_copter"})

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_CAMP_SUFFIX = re.compile(r"_\d+$")


def norm(name: str | None) -> str:
    """"AirDefense" / "BB Air Bombs" / "x-bow" -> "air_defense" / "air_bombs" / "x_bow"."""
    if not name:
        return ""
    s = _CAMEL.sub("_", name.strip().replace(".", "").replace("'", "")).lower()
    s = _NON_ALNUM.sub("_", s).strip("_")
    for prefix in ("bb_",):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s


def ready_units(army: Iterable[ArmySlot] | None) -> set[str]:
    return {norm(s.name) for s in (army or []) if s.ready and s.count > 0}


def defense_labels(base: BaseAnalysis | None) -> set[str]:
    if base is None:
        return set()
    return {norm(d.label) for d in base.defenses}


def _join_capped(parts: list[str], max_chars: int) -> str:
    """Gabung kalimat dengan spasi; kalimat yang tidak muat dilewati, hasil <= max_chars."""
    if max_chars <= 0:
        return ""
    out = ""
    for p in parts:
        cand = f"{out} {p}" if out else p
        if len(cand) <= max_chars:
            out = cand
    if not out and parts:
        first = parts[0]
        out = first if len(first) <= max_chars else first[: max_chars - 1].rstrip() + "…"
    return out


# ---------- Home Village ----------

def _home_rules(base: BaseAnalysis, units: set[str]) -> list[str]:
    defs = defense_labels(base)
    rules: list[str] = []
    air = units & AIR_MAIN
    tanks = units & GROUND_TANKS
    support = units & GROUND_SUPPORT
    heroes = units & HEROES
    has_ad = "air_defense" in defs
    if air:
        line = "AIR:"
        zap = units & ZAP_SPELLS
        if zap:
            line += f" {'/'.join(sorted(zap))} AD dulu t=0{'' if has_ad else ' (AD belum terlihat)'};"
        line += " funnel 2 sudut t=1s; line " + "/".join(sorted(air)) + " di belakang tank/hero ke AD sisa"
        rules.append(line + ".")
    if tanks or (support and not air):
        tank_txt = "/".join(sorted(tanks)) if tanks else "hero"
        after = "WB (+1.5s)" if units & WALL_BREAKERS else "DPS utama (+1.5s)"
        line = f"GROUND: funnel sudut dulu, {tank_txt} tahan defense sebelum {after}"
        if "healer" in units:
            line += ", healer tepat di belakang tank/AQ sisi SAMA"
        rules.append(line + ".")
    elif units & WALL_BREAKERS:
        rules.append("WB setelah tank/hero kena tembak (+1.5s), bukan duluan.")
    if "archer_queen" in units and "healer" in units and not air:
        rules.append("Queen Walk: AQ+healer buka sisi, sisa army masuk lewat jalurnya.")
    spells: list[str] = []
    if "rage" in units:
        spells.append("Rage di jalur core")
    if "freeze" in units:
        spells.append("Freeze AD/Inferno")
    if "heal" in units:
        spells.append("Heal jalur splash core")
    if "poison" in units:
        spells.append("Poison CC/hero musuh")
    if "jump" in units:
        spells.append("Jump ke core TH")
    if spells:
        rules.append(", ".join(spells) + ".")
    if heroes:
        rules.append("Ability BK/AQ saat ditekan" + (", GW saat damage core" if "grand_warden" in heroes else "")
                     + "; jangan barengan.")
    rules.append("Funnel tepi luar dulu; jangan tumpuk 1 titik.")
    return rules


# ---------- Builder Base ----------

def _builder_rules(base: BaseAnalysis, army: list[ArmySlot], units: set[str], stage: int) -> list[str]:
    camps: dict[str, int] = {}
    for u in units:
        camps[_CAMP_SUFFIX.sub("", u)] = camps.get(_CAMP_SUFFIX.sub("", u), 0) + 1
    units = set(camps)  # baby_dragon_2 -> baby_dragon (camp kedua unit yang sama)
    defs = defense_labels(base)
    rules: list[str] = []
    tanks = sorted(units & BB_TANKS)
    if stage >= 2:
        lead = "/".join(tanks) if tanks else "unit tersehat"
        rules.append(f"STAGE2: buka dgn {lead}, lindungi survivor rapuh, serang sisi O.T.T.O Outpost.")
    push = tanks + [u for u in ("cannon_cart", "sneaky_archer") if u in units]
    line = ("+".join(push) if push else "Tank") + " push bareng sisi BH"
    if "crusher" in defs:
        line += ", JAUH dari Crusher"
    n_slots = len([s for s in army if s.ready and s.count > 0])
    if n_slots >= 3:
        line += "; funnel 2 sudut"
    rules.append(line + ".")
    if camps.get("baby_dragon", 0) >= 2:  # prioritas: muat juga di Stage 2 (cap 320)
        rules.append("Camp Baby Dragon sebar berjauhan (Tantrum).")
    if "cannon_cart" in units:
        rules.append("cannon_cart TOGGLE: Mortar lalu Wheels ~9s, akhiri Wheels.")
    if "baby_dragon" in units:
        away = [x for x in ("air_bombs", "firecrackers") if x in defs]
        txt = "Baby Dragon flank lebar"
        if away:
            txt += " jauh dari " + "/".join("AirBombs" if a == "air_bombs" else "Firecrackers" for a in away)
        rules.append(txt + ".")
    if "sneaky_archer" in units:
        rules.append("Sneaky Archer stagger 1.2-1.8s.")
    if units & {"cannon_cart", "boxer_giant", "baby_dragon"}:
        rules.append("Ability troop >=4s stlh SEMUA deploy.")
    if units & {"battle_machine", "battle_copter"}:
        rules.append("Hero ability tiap ~15s.")
    return rules


def select_pro_playbook(
    mode: Literal["home", "builder"],
    base: BaseAnalysis,
    army: list[ArmySlot],
    *,
    stage: int = 1,
    max_chars: int = PLAYBOOK_MAX_CHARS,
) -> str:
    """Doktrin pro singkat untuk battle ini (hanya unit/spell/defense yang ada), <= max_chars."""
    army = list(army or [])
    units = ready_units(army)
    if mode == "builder":
        rules = _builder_rules(base, army, units, stage)
    else:
        rules = _home_rules(base, units)
    return _join_capped(rules, max_chars)
