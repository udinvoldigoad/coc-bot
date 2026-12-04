"""Note Action deterministik (diisi kode, bukan LLM) + lightning ke Air Defense.

Format note:
- deploy troop tersebar : "<unit> sisi <TL|TR|BL|BR> <kumulatif>/<total>"  mis. "dragon sisi TL 2/9"
- deploy hero/siege/cc  : "<unit> sisi <S>"
- spell                 : "<unit> ke <target>"   target = AD/TH/core/PATH1/label defense
- hero_ability          : "hero ability"
- wait                  : "tunggu"
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict

from core.contracts import Action, ArmySlot, BaseAnalysis, Detection, Point, Side

from . import config
from .geometry import SIDE_ABBR, centroid
from .hud import SafeZone

log = logging.getLogger(__name__)

HERO_ABILITY_NOTE = "hero ability"
WAIT_NOTE = "tunggu"


def deploy_notes(unit: str, side: Side, counts: list[int]) -> list[str]:
    total = sum(counts)
    out, cum = [], 0
    for n in counts:
        cum += n
        out.append(f"{unit} sisi {SIDE_ABBR[side]} {cum}/{total}")
    return out


def single_note(unit: str, side: Side) -> str:
    return f"{unit} sisi {SIDE_ABBR[side]}"


def label_abbr(label: str) -> str:
    return config.NOTE_LABEL_ABBR.get(label, label)


def spell_note(unit: str, target: str) -> str:
    return f"{unit} ke {target}"


def target_label(target: str, base: BaseAnalysis) -> str:
    """Label note untuk target LLM: "TH" | "core" | label defense D<i> | "PATH<n>"."""
    t = target.strip().upper()
    if t == "CORE":
        return "core"
    if t.startswith("D") and t[1:].isdigit() and int(t[1:]) < len(base.defenses):
        return label_abbr(base.defenses[int(t[1:])].label)
    return t


# ---------- Lightning ke Air Defense ----------

def air_defenses(base: BaseAnalysis) -> list[Detection]:
    return [d for d in base.defenses if d.label == config.AIR_DEFENSE_LABEL]


def attack_origin(actions: list[Action], army: list[ArmySlot]) -> Point | None:
    """Pusat titik deploy troop utama (troop dengan total count terbesar di plan)."""
    kinds = {s.name: s.kind for s in army}
    pos: dict[str, list[Point]] = defaultdict(list)
    cnt: dict[str, int] = defaultdict(int)
    for a in actions:
        if a.type == "deploy" and a.pos is not None and kinds.get(a.unit) == "troop":
            pos[a.unit].append(a.pos)
            cnt[a.unit] += a.count
    if not cnt:
        pts = [a.pos for a in actions if a.type == "deploy" and a.pos is not None]
        return centroid(pts)
    main = max(cnt, key=lambda u: cnt[u])  # seri: urutan pertama muncul
    return centroid(pos[main])


def lightning_to_air_defense(actions: list[Action], base: BaseAnalysis, army: list[ArmySlot],
                             zone: SafeZone | None = None) -> list[Action]:
    """Arahkan SEMUA lightning di plan ke Air Defense (deterministik, override target LLM/rule).

    Tanpa AD terdeteksi atau plan tanpa lightning: `actions` dikembalikan apa adanya
    (lightning tidak ditambahkan kalau LLM tidak memakainya; rule-based selalu memakai
    semua spell). Total zap = total count lightning di plan. AD diurutkan dari yang paling
    dekat titik deploy troop utama; tiap AD dapat config.LIGHTNING_PER_AD zap, sisa ke AD
    berikutnya; kelebihan (semua AD sudah dapat jatah) ditumpuk ke AD pertama. Waktu mulai
    = lightning pertama di plan, antar-AD berjarak config.RULE_STEP_MS.
    """
    ads = air_defenses(base)
    old = [a for a in actions if a.type == "spell" and a.unit in config.LIGHTNING_UNITS]
    deploys = [a for a in actions if a.type == "deploy"]
    if not ads or not old or not deploys:
        return actions
    t0 = min(a.t_ms for a in old)
    origin = attack_origin(actions, army) or deploys[0].pos
    ads = sorted(ads, key=lambda d: math.dist(d.bbox.center, origin))  # type: ignore[arg-type]
    zone = zone or SafeZone(base, army)

    new: list[Action] = []
    t = t0
    for unit in dict.fromkeys(a.unit for a in old):
        alloc = [0] * len(ads)
        left = sum(a.count for a in old if a.unit == unit)
        for i in range(len(ads)):
            alloc[i] = min(config.LIGHTNING_PER_AD, left)
            left -= alloc[i]
        alloc[0] += left
        for ad, n in zip(ads, alloc):
            if n <= 0:
                continue
            pos = zone.safe_point(ad.bbox.center, f"{unit} ke AD")
            new.append(Action(t, "spell", unit, pos, n, spell_note(unit, "AD")))
            t += config.RULE_STEP_MS
    log.info("lightning ke AD: %s", [(a.pos, a.count) for a in new])
    rest = [a for a in actions if a not in old]
    return sorted(rest + new, key=lambda a: a.t_ms)
