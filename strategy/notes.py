"""Note Action deterministik (diisi kode, bukan LLM) + lightning ke Air Defense.

Format note:
- deploy troop tersebar : "<unit> sisi <TL|TR|BL|BR> <kumulatif>/<total>"  mis. "dragon sisi TL 2/9"
- deploy hero/siege/cc  : "<unit> sisi <S>"
- spell                 : "<unit> ke <target>"   target = AD/TH/core/PATH1/label defense
- lightning cadangan AD : "lightning ke AD (+1 cadangan)" (bila LIGHTNING_SINGLE_SPARE_TO_AD & sisa 1)
- lightning tidak ke AD : "lightning bukan ke AD: butuh N, ada M" / "lightning sisa ke X: AD butuh N, sisa R"
- hero_ability          : "hero ability"
- wait                  : "tunggu"
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict

from core.contracts import Action, ArmySlot, BaseAnalysis, Detection, Point, Side

from . import config
from . import game_data
from .geometry import SIDE_ABBR, centroid, core_target, defenses_by_path_distance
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


def ad_zaps_needed(base: BaseAnalysis, th_level: int | None = None) -> tuple[int, int, bool]:
    """(zap per AD, level TH yang dipakai, level TH diketahui?).

    Level TH: argumen `th_level`, lalu angka di label base.town_hall (bila vision
    menyertakannya), selain itu tidak diketahui -> config.LIGHTNING_ASSUMED_TH (TH11).
    """
    if th_level is None and base.town_hall is not None:
        th_level = game_data.th_level_from_label(base.town_hall.label)
    known = th_level is not None
    th = th_level if known else config.LIGHTNING_ASSUMED_TH
    return game_data.zaps_per_air_defense(th, config.LIGHTNING_SPELL_LEVEL), th, known


_unverified_logged = False


def _log_unverified_once(need: int, th: int, known: bool) -> None:
    global _unverified_logged
    if config.LIGHTNING_AD_VERIFIED_LIVE or _unverified_logged:
        return
    _unverified_logged = True
    log.warning("zap per AD BELUM diverifikasi di live: %d zap (lightning L%d vs AD max TH%d%s, data wiki %s)",
                need, config.LIGHTNING_SPELL_LEVEL, th, "" if known else " asumsi", game_data.SOURCE_ACCESSED)


def _in_ad(p: Point | None, ads: list[Detection]) -> bool:
    return p is not None and any(d.bbox.x <= p[0] <= d.bbox.x + d.bbox.w and d.bbox.y <= p[1] <= d.bbox.y + d.bbox.h
                                 for d in ads)


def _other_target(old: list[Action], ads: list[Detection], base: BaseAnalysis, origin: Point,
                  zone: SafeZone, unit: str) -> tuple[Point, str]:
    """Target lightning selain AD: target lama (LLM/rule) yang bukan AD, else defense non-AD
    terdekat jalur deploy -> core, else core."""
    for a in old:
        if not _in_ad(a.pos, ads):
            label = a.note.split(" ke ", 1)[1] if " ke " in a.note else "target"
            return a.pos, label  # type: ignore[return-value]
    core = core_target(base) or origin
    others = [d for d in defenses_by_path_distance(base, origin, core) if d.label != config.AIR_DEFENSE_LABEL]
    if others:
        return zone.safe_point(others[0].bbox.center, unit), label_abbr(others[0].label)
    return zone.safe_point(core, unit), "core"


def lightning_to_air_defense(actions: list[Action], base: BaseAnalysis, army: list[ArmySlot],
                             zone: SafeZone | None = None, th_level: int | None = None) -> list[Action]:
    """Arahkan lightning di plan ke Air Defense bila cukup untuk menghancurkannya
    (deterministik, override target LLM/rule).

    - Tanpa AD terdeteksi atau plan tanpa lightning: `actions` dikembalikan apa adanya
      (lightning tidak ditambahkan kalau LLM tidak memakainya).
    - Zap per AD = ceil(HP AD level maks TH / damage lightning config.LIGHTNING_SPELL_LEVEL)
      dari strategy/game_data.py (wiki); TH tidak diketahui -> TH11. BELUM diverifikasi live.
    - Total lightning < zap per AD: TIDAK ke AD; target lama dipertahankan (yang mengarah ke
      AD dipindah ke target lain), note "lightning bukan ke AD: butuh N, ada M".
    - Cukup: AD terdekat titik deploy troop utama dapat N zap, AD berikutnya hanya bila sisa
      >= N. Bila `config.LIGHTNING_SINGLE_SPARE_TO_AD` aktif dan sisa tepat 1 (`rest == 1`,
      `k >= 1`), 1 zap cadangan digabung ke AD pertama (`count = N + 1`, note
      `"lightning ke AD (+1 cadangan)"`); bila sisa >= 2 (atau flag False), sisa ke target
      lain dengan note `"lightning sisa ke X: AD butuh N, sisa R"`.
    Waktu mulai = lightning pertama di plan, antar-action berjarak config.RULE_STEP_MS.
    """
    ads = air_defenses(base)
    old_all = [a for a in actions if a.type == "spell" and a.unit in config.LIGHTNING_UNITS]
    deploys = [a for a in actions if a.type == "deploy"]
    if not ads or not old_all or not deploys:
        return actions
    need, th, known = ad_zaps_needed(base, th_level)
    _log_unverified_once(need, th, known)
    origin = attack_origin(actions, army) or deploys[0].pos
    ads = sorted(ads, key=lambda d: math.dist(d.bbox.center, origin))  # type: ignore[arg-type]
    zone = zone or SafeZone(base, army)

    new: list[Action] = []
    for unit in dict.fromkeys(a.unit for a in old_all):
        old = [a for a in old_all if a.unit == unit]
        total = sum(a.count for a in old)
        if total < need:
            note = f"{unit} bukan ke AD: butuh {need}, ada {total}"
            other: tuple[Point, str] | None = None
            for a in old:
                pos = a.pos
                if _in_ad(pos, ads):
                    other = other or _other_target(old, ads, base, origin, zone, unit)
                    pos = other[0]
                new.append(Action(a.t_ms, "spell", unit, pos, a.count, note))
            log.info("%s (TH%d%s)", note, th, "" if known else " asumsi")
            continue
        t = min(a.t_ms for a in old)
        k = min(len(ads), total // need)
        rest = total - k * need
        merge_spare = config.LIGHTNING_SINGLE_SPARE_TO_AD and rest == 1 and k >= 1
        for idx, ad in enumerate(ads[:k]):
            pos = zone.safe_point(ad.bbox.center, f"{unit} ke AD")
            extra = 1 if (merge_spare and idx == 0) else 0
            note = f"{spell_note(unit, 'AD')} (+1 cadangan)" if extra else spell_note(unit, "AD")
            new.append(Action(t, "spell", unit, pos, need + extra, note))
            t += config.RULE_STEP_MS
        if merge_spare:
            rest = 0
        if rest > 0:
            pos, label = _other_target(old, ads, base, origin, zone, unit)
            why = f"AD butuh {need}, sisa {rest}" if k < len(ads) else f"semua AD dapat {need}"
            new.append(Action(t, "spell", unit, pos, rest, f"{unit} sisa ke {label}: {why}"))
        log.info("%s ke AD: %d AD x %d zap%s, sisa %d (TH%d%s)", unit, k, need,
                 " (+1 cadangan)" if merge_spare else "", rest, th, "" if known else " asumsi")
    rest_actions = [a for a in actions if a not in old_all]
    return sorted(rest_actions + new, key=lambda a: a.t_ms)
