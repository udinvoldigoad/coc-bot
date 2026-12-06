"""Memori taktik episodik persisten (3 tingkat): playbook pro -> episode mirip -> statistik.

`StrategyMemory` menyimpan ringkasan tiap battle (army, base, sisi masuk, gaya sebaran,
ability/spell, hasil, skor 0..1, pelajaran 1 kalimat) ke JSON (atomic write, schema v1,
ring buffer `max_episodes`). `recall_for_prompt` merangkai blok teks ringkas untuk prompt
LLM, SELALU <= `max_chars`:

1. playbook pro (`strategy.playbook.select_pro_playbook`, <= 320 char),
2. 1-2 episode MENANG + 1 episode HINDARI yang paling mirip battle sekarang,
3. 1 baris statistik kalau episode mode ini >= 3.

`path=None` = hanya di memori (tidak ditulis ke disk); `enabled=False` = no-op total.
File rusak/tidak terbaca -> warning + mulai kosong, tidak pernah crash.
Dipakai `LLMStrategy` (HV), `BBStrategy` (T52), dan pipeline (T54).
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal

from core.contracts import ArmySlot, BaseAnalysis, BattlePlan, Point, SpawnPoint

from .geometry import SIDE_ABBR
from .playbook import PLAYBOOK_MAX_CHARS, norm, select_pro_playbook

log = logging.getLogger(__name__)

DEFAULT_MEMORY_PATH = Path("debug_out/strategy_memory.json")
SCHEMA_VERSION = 1
RECALL_MAX_CHARS = 750

WIN_SCORE = 0.65
AVOID_SCORE = 0.45
STAGGER_GAP_MS = 1000
WIDE_SPAN_PX = 120
FALLBACK_PENALTY = 0.05
STAGE2_FLOOR = 0.70
BB_STAGE1_PCT_W = 0.68      # BB 1-stage: bobot persen/100
BB_STAGE1_STAR_W = 0.42     # BB 1-stage: bobot bintang/3 (jumlah > 1, dijepit BB_STAGE1_CAP)
BB_STAGE1_CAP = 0.90        # 3★ 100% Stage 1 < Stage 2 6★ 200% (1.0)
SIDES = ("TL", "TR", "BL", "BR")

Mode = Literal["home", "builder"]

_HALL_LABELS = {"town_hall", "builder_hall"}
_BB_KEY_DEFENSES = ("crusher", "air_bombs", "firecrackers", "roaster", "mega_tesla", "giant_cannon",
                    "lava_launcher", "multi_mortar", "x_bow")


@dataclass(frozen=True)
class BattleEpisode:
    timestamp: str
    mode: Mode
    stage: int
    army_signature: str
    army_units: list[str]
    base_signature: str
    entry_sides: list[str]
    spread_style: str          # "two_side_funnel" | "wide_spread" | "single_point" | "staggered"
    abilities_used: list[str]
    spells_used: list[str]
    stars: int | None
    destruction_pct: int | None
    stages_played: int
    fallback: bool
    repairs: int
    score: float               # normalized 0.0..1.0
    lesson: str


_EPISODE_FIELDS = {f.name for f in fields(BattleEpisode)}


# ---------- Ringkasan army / base / plan ----------

def army_summary(army: Iterable[ArmySlot] | None) -> tuple[str, list[str]]:
    """("name:count,..." urut nama, [nama unit urut]) dari slot ready."""
    counts: dict[str, int] = {}
    for s in army or []:
        if s.ready and s.count > 0:
            counts[s.name] = counts.get(s.name, 0) + s.count
    names = sorted(counts)
    return ",".join(f"{n}:{counts[n]}" for n in names), names


def _ref_point(base: BaseAnalysis) -> Point:
    if base.core_center is not None:
        return base.core_center
    hall = _hall(base)
    if hall is not None:
        return hall.bbox.center
    w, h = base.screen_size
    return (w // 2, h // 2)


def _hall(base: BaseAnalysis):
    if base.town_hall is not None:
        return base.town_hall
    return next((d for d in base.other_buildings if norm(d.label) in _HALL_LABELS), None)


def side_of(pos: Point, base: BaseAnalysis | None) -> str | None:
    """Sisi (TL/TR/BL/BR) sebuah titik: spawn point terdekat kalau ada, selain itu kuadran
    relatif terhadap core (core_center -> hall -> tengah layar)."""
    if base is None:
        return None
    if base.spawn_points:
        sp: SpawnPoint = min(base.spawn_points,
                             key=lambda s: (s.pos[0] - pos[0]) ** 2 + (s.pos[1] - pos[1]) ** 2)
        return SIDE_ABBR[sp.side]
    return _quadrant(pos, _ref_point(base))


def _quadrant(pos: Point, ref: Point) -> str:
    top = pos[1] < ref[1]
    left = pos[0] < ref[0]
    return ("T" if top else "B") + ("L" if left else "R")


def _core_zone(base: BaseAnalysis) -> str:
    w, h = base.screen_size
    if base.core_center is None and _hall(base) is None:
        return "unknown"
    x, y = _ref_point(base)
    dx, dy = (x - w / 2) / max(w, 1), (y - h / 2) / max(h, 1)
    if abs(dx) <= 0.08 and abs(dy) <= 0.12:
        return "center"
    if abs(dx) / 0.08 >= abs(dy) / 0.12:
        return "right" if dx > 0 else "left"
    return "bottom" if dy > 0 else "top"


def base_summary(mode: str, base: BaseAnalysis | None) -> str:
    """Ringkasan base pendek, mis. "th=TownHall10,ad=4,def=9,core=center" atau
    "bh=BuilderHall,crusher=BL,air_bombs=TR". Aman untuk TH None / defenses kosong."""
    if base is None:
        return "unknown"
    hall = _hall(base)
    ref = _ref_point(base)
    labels = [norm(d.label) for d in base.defenses]
    if mode == "builder":
        parts = [f"bh={hall.label if hall is not None else 'none'}"]
        for key in _BB_KEY_DEFENSES:
            hits = [d for d in base.defenses if norm(d.label) == key]
            if hits:
                sides = sorted({_quadrant(d.bbox.center, ref) for d in hits})
                parts.append(f"{key}={'+'.join(sides)}")
        parts.append(f"def={len(labels)}")
        return ",".join(parts)
    parts = [f"th={hall.label if hall is not None else 'none'}",
             f"ad={labels.count('air_defense')}",
             f"def={len(labels)}",
             f"core={_core_zone(base)}"]
    return ",".join(parts)


def plan_summary(base: BaseAnalysis | None, plan: BattlePlan | None) -> tuple[list[str], str, list[str], list[str]]:
    """(entry_sides, spread_style, abilities_used, spells_used) dari plan."""
    if plan is None:
        return [], "single_point", [], []
    deploys = [a for a in plan.actions if a.type == "deploy" and a.pos is not None]
    sides_seq: list[str] = []
    by_side: dict[str, list[Point]] = {}
    for a in deploys:
        s = side_of(a.pos, base) if base is not None else None  # type: ignore[arg-type]
        if s is None:
            continue
        if s not in sides_seq:
            sides_seq.append(s)
        by_side.setdefault(s, []).append(a.pos)  # type: ignore[arg-type]
    entry = [s for s in SIDES if s in sides_seq]

    abilities = sorted({a.unit for a in plan.actions
                        if a.unit and "ability" in str(a.type)})
    spells = sorted({a.unit for a in plan.actions if a.type == "spell" and a.unit})

    if len(entry) >= 2:
        style = "two_side_funnel"
    elif _staggered(deploys):
        style = "staggered"
    elif any(_wide(pts) for pts in by_side.values()):
        style = "wide_spread"
    else:
        style = "single_point"
    return entry, style, abilities, spells


def _staggered(deploys) -> bool:
    last: dict[str, int] = {}
    for a in deploys:
        if a.unit in last and a.t_ms - last[a.unit] >= STAGGER_GAP_MS:
            return True
        last[a.unit] = a.t_ms
    return False


def _wide(points: list[Point]) -> bool:
    distinct = list(dict.fromkeys(points))
    if len(distinct) < 3:
        return False
    span = max(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 for a in distinct for b in distinct)
    return span >= WIDE_SPAN_PX


# ---------- Skor & pelajaran ----------

def score_episode(mode: str, stars: int | None, destruction_pct: int | None, *,
                  stages_played: int = 1, fallback: bool = False) -> float:
    """Skor 0..1. Hasil tidak diketahui -> 0.5 (minus penalti fallback).

    HV: rata-rata bintang/3 & persen/100.
    BB 1-stage (`stages_played <= 1`, maks 3★/100%): `BB_STAGE1_PCT_W * pct/100 +
    BB_STAGE1_STAR_W * bintang/3`, dijepit <= `BB_STAGE1_CAP` (0★ 30% ~0.2 AVOID,
    1★ 50-60% ~0.48-0.55 MIXED, 2★ 60% ~0.69 PROVEN, 3★ 100% = 0.90).
    BB 2-stage (maks 6★/200%): `STAGE2_FLOOR` naik mulus ke 1.0 di 6★ 200%. Persen > 100
    atau bintang > 3 berarti Stage 2 tercapai walau `stages_played` tidak diisi.
    """
    if mode == "builder":
        stage2 = (stages_played >= 2 or (destruction_pct is not None and destruction_pct > 100)
                  or (stars is not None and stars > 3))
        if stage2:
            parts = []
            if destruction_pct is not None:
                parts.append(min(1.0, max(0, destruction_pct) / 200.0))
            if stars is not None:
                parts.append(max(0, min(6, stars)) / 6)
            frac = sum(parts) / len(parts) if parts else 0.0
            s = STAGE2_FLOOR + (1.0 - STAGE2_FLOOR) * frac
        else:
            st = None if stars is None else max(0, min(3, stars)) / 3
            pct = None if destruction_pct is None else min(1.0, max(0, destruction_pct) / 100.0)
            if pct is not None and st is not None:
                s = min(BB_STAGE1_CAP, BB_STAGE1_PCT_W * pct + BB_STAGE1_STAR_W * st)
            elif pct is not None:
                s = min(BB_STAGE1_CAP, pct)
            elif st is not None:
                s = min(BB_STAGE1_CAP, st)
            else:
                s = 0.5 - (FALLBACK_PENALTY if fallback else 0.0)
    else:
        st = None if stars is None else max(0, min(3, stars)) / 3
        pc = None if destruction_pct is None else max(0, min(100, destruction_pct)) / 100
        if st is not None and pc is not None:
            s = 0.5 * st + 0.5 * pc
        elif st is not None:
            s = st
        elif pc is not None:
            s = pc
        else:
            s = 0.5 - (FALLBACK_PENALTY if fallback else 0.0)
    return round(max(0.0, min(1.0, s)), 3)


def _result_text(stars: int | None, pct: int | None, fallback: bool) -> str:
    parts = []
    if pct is not None:
        parts.append(f"{pct}%")
    if stars is not None:
        parts.append(f"({stars}★)" if parts else f"{stars}★")
    txt = " ".join(parts) or "hasil ?"
    return txt + (" [fallback]" if fallback else "")


def make_lesson(mode: str, score: float, style: str, sides: list[str], abilities: list[str],
                spells: list[str], stars: int | None, pct: int | None, fallback: bool) -> str:
    """1 kalimat taktik deterministik."""
    where = "+".join(sides) or "?"
    result = _result_text(stars, pct, fallback)
    extras = []
    if abilities:
        extras.append("troop abilities" if mode == "builder" else "hero abilities")
    if spells:
        extras.append("/".join(spells))
    extra_txt = (" + " + " + ".join(extras)) if extras else ""
    if score >= WIN_SCORE:
        return f"PROVEN: {style} {where}{extra_txt} scored {result}"
    if score <= AVOID_SCORE:
        tries = []
        if style in ("single_point", "staggered") or len(sides) < 2:
            tries.append("2-side funnel")
        if not abilities:
            tries.append("activate troop abilities" if mode == "builder" else "time hero abilities")
        if mode == "home" and not spells:
            tries.append("spells on core path")
        if not tries:
            # Funnel 2 sisi + ability sudah dipakai: urutan tank->DPS bukan masalahnya, yang
            # perlu diganti sisi masuknya (menabrak defense kunci).
            tries.append("switch entry side away from key defense")
        without = " without abilities" if not abilities else ""
        return f"AVOID: {style} on {where}{without} scored {result} — try {' + '.join(tries)}"
    return f"MIXED: {style} {where}{extra_txt} scored {result} — refine funnel/timing"


# ---------- Kemiripan ----------

def _jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def _sig_tokens(sig: str) -> set[str]:
    return {t for t in sig.split(",") if t}


def _cap(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 1)].rstrip() + "…"


# ---------- StrategyMemory ----------

class StrategyMemory:
    """Memori taktik episodik; lihat docstring modul."""

    def __init__(
        self,
        path: Path | str | None = DEFAULT_MEMORY_PATH,
        *,
        max_episodes: int = 200,
        enabled: bool = True,
    ) -> None:
        self.path: Path | None = Path(path) if path is not None else None
        self.max_episodes = max(1, int(max_episodes))
        self.enabled = enabled
        self._lock = threading.Lock()
        self._episodes: list[BattleEpisode] = []
        if self.enabled and self.path is not None:
            self._episodes = self._load()[-self.max_episodes:]
            try:
                self.recalibrate()
            except Exception as e:  # tidak pernah crash saat start
                log.warning("memori taktik: kalibrasi ulang gagal: %s", e)

    @property
    def episodes(self) -> list[BattleEpisode]:
        with self._lock:
            return list(self._episodes)

    # ----- persistensi -----

    def _load(self) -> list[BattleEpisode]:
        assert self.path is not None
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("episodes"), list):
                raise ValueError("format tidak dikenal")
        except Exception as e:  # JSON rusak, encoding, permission, dll
            log.warning("memori taktik %s tidak terbaca (%s), mulai kosong", self.path, e)
            return []
        out: list[BattleEpisode] = []
        for raw in data["episodes"]:
            ep = _episode_from_dict(raw)
            if ep is not None:
                out.append(ep)
        skipped = len(data["episodes"]) - len(out)
        if skipped:
            log.warning("memori taktik: %d episode rusak dilewati", skipped)
        return out

    def _save(self) -> None:
        if self.path is None:
            return
        payload = {"version": SCHEMA_VERSION, "episodes": [asdict(e) for e in self._episodes]}
        text = json.dumps(payload, ensure_ascii=False, indent=1)
        tmp_name = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent)
            os.close(fd)
            Path(tmp_name).write_text(text, encoding="utf-8")
            os.replace(tmp_name, self.path)
            tmp_name = None
        except Exception as e:
            log.warning("memori taktik gagal disimpan ke %s: %s", self.path, e)
        finally:
            if tmp_name is not None:
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass

    # ----- rekam -----

    def record_episode(
        self,
        *,
        mode: Mode,
        base: BaseAnalysis | None,
        army: list[ArmySlot] | None,
        plan: BattlePlan | None,
        stars: int | None = None,
        destruction_pct: int | None = None,
        stage: int = 1,
        stages_played: int = 1,
        fallback: bool = False,
        repairs: int = 0,
    ) -> BattleEpisode | None:
        """Ringkas + simpan satu battle. None kalau memori nonaktif atau ringkasan gagal."""
        if not self.enabled:
            return None
        try:
            army_sig, units = army_summary(army)
            entry, style, abilities, spells = plan_summary(base, plan)
            score = score_episode(mode, stars, destruction_pct, stages_played=stages_played, fallback=fallback)
            ep = BattleEpisode(
                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                mode=mode,
                stage=int(stage),
                army_signature=army_sig,
                army_units=units,
                base_signature=base_summary(mode, base),
                entry_sides=entry,
                spread_style=style,
                abilities_used=abilities,
                spells_used=spells,
                stars=stars,
                destruction_pct=destruction_pct,
                stages_played=int(stages_played),
                fallback=bool(fallback),
                repairs=int(repairs),
                score=score,
                lesson=make_lesson(mode, score, style, entry, abilities, spells, stars, destruction_pct, fallback),
            )
        except Exception as e:
            log.warning("memori taktik: episode gagal diringkas: %s", e)
            return None
        with self._lock:
            self._episodes.append(ep)
            if len(self._episodes) > self.max_episodes:
                del self._episodes[: len(self._episodes) - self.max_episodes]
            self._save()
        return ep

    # ----- kalibrasi ulang -----

    def recalibrate(self) -> int:
        """Hitung ulang `score` & `lesson` episode builder dengan rumus sekarang.

        Episode lama (rumus BB persen/150 & bintang/6 untuk 1-stage) diperbaiki di tempat;
        schema v1 tidak berubah. Disimpan atomic hanya kalau ada yang berubah. Return jumlah
        episode yang berubah. Idempoten; dipanggil otomatis saat memuat file.
        """
        if not self.enabled:
            return 0
        with self._lock:
            changed = 0
            for k, ep in enumerate(self._episodes):
                if ep.mode != "builder":
                    continue
                try:
                    score = score_episode(ep.mode, ep.stars, ep.destruction_pct,
                                          stages_played=ep.stages_played, fallback=ep.fallback)
                    lesson = make_lesson(ep.mode, score, ep.spread_style, ep.entry_sides, ep.abilities_used,
                                         ep.spells_used, ep.stars, ep.destruction_pct, ep.fallback)
                except Exception as e:  # data episode aneh: biarkan apa adanya
                    log.warning("memori taktik: episode gagal dikalibrasi ulang: %s", e)
                    continue
                if score != ep.score or lesson != ep.lesson:
                    self._episodes[k] = replace(ep, score=score, lesson=lesson)
                    changed += 1
            if changed:
                log.info("memori taktik: %d episode builder dikalibrasi ulang", changed)
                self._save()
            return changed

    # ----- recall -----

    def _similarity(self, ep: BattleEpisode, units: list[str], base_sig: str, stage: int,
                    rank: int, total: int) -> float:
        sim = 0.6 * _jaccard(ep.army_units, units) + 0.4 * _jaccard(_sig_tokens(ep.base_signature),
                                                                    _sig_tokens(base_sig))
        sim += 0.1 * (rank + 1) / max(total, 1)  # recency: episode terbaru sedikit lebih berat
        if ep.mode == "builder" and ep.stage == stage:
            sim += 0.15
        return sim

    def recall_for_prompt(
        self,
        mode: Mode,
        base: BaseAnalysis,
        army: list[ArmySlot],
        *,
        stage: int = 1,
        max_chars: int = RECALL_MAX_CHARS,
    ) -> str:
        """Blok konteks untuk prompt LLM; SELALU <= max_chars."""
        if max_chars <= 0:
            return ""
        lines: list[str] = []
        try:
            pb = select_pro_playbook(mode, base, army, stage=stage, max_chars=min(PLAYBOOK_MAX_CHARS, max_chars))
            if pb:
                lines.append(pb)
        except Exception as e:
            log.warning("playbook gagal: %s", e)
        if self.enabled:
            lines.extend(self._episode_lines(mode, base, army, stage))
        out = ""
        for line in lines:
            cand = f"{out}\n{line}" if out else line
            if len(cand) <= max_chars:
                out = cand
            elif not out:
                out = _cap(line, max_chars)
            else:
                room = max_chars - len(out) - 1
                if room >= 40:
                    out = f"{out}\n{_cap(line, room)}"
                break
        return out[:max_chars]

    def _episode_lines(self, mode: Mode, base: BaseAnalysis, army: list[ArmySlot], stage: int) -> list[str]:
        eps = [e for e in self.episodes if e.mode == mode]
        if not eps:
            return []
        _, units = army_summary(army)
        base_sig = base_summary(mode, base)
        sims = {id(e): self._similarity(e, units, base_sig, stage, i, len(eps)) for i, e in enumerate(eps)}
        wins = sorted((e for e in eps if e.score >= WIN_SCORE), key=lambda e: sims[id(e)] * e.score, reverse=True)
        bad = sorted((e for e in eps if e.score <= AVOID_SCORE), key=lambda e: sims[id(e)] * (1 - e.score),
                     reverse=True)
        lines = [f"MENANG: {e.lesson}" for e in _dedupe_lessons(wins)[:2]]
        lines += [f"HINDARI: {e.lesson}" for e in bad[:1]]
        if len(eps) >= 3:
            lines.append(_stats_line(eps))
        return lines

    # ----- laporan -----

    def report(self, mode: str | None = None) -> str:
        eps = [e for e in self.episodes if mode is None or e.mode == mode]
        label = mode or "semua"
        if not eps:
            return f"Memori taktik ({label}): kosong."
        avg = sum(e.score for e in eps) / len(eps)
        wins = sum(1 for e in eps if e.score >= WIN_SCORE)
        lines = [f"Memori taktik ({label}): {len(eps)} episode, win {wins}/{len(eps)} "
                 f"({100 * wins / len(eps):.0f}%), skor rata-rata {avg:.2f}"]
        lines.append(_stats_line(eps))
        best = max(eps, key=lambda e: e.score)
        worst = min(eps, key=lambda e: e.score)
        lines.append(f"Terbaik: {best.lesson}")
        if worst is not best:
            lines.append(f"Terburuk: {worst.lesson}")
        return "\n".join(lines)


def _dedupe_lessons(eps: list[BattleEpisode]) -> list[BattleEpisode]:
    seen: set[str] = set()
    out = []
    for e in eps:
        if e.lesson not in seen:
            seen.add(e.lesson)
            out.append(e)
    return out


def _stats_line(eps: list[BattleEpisode]) -> str:
    n = len(eps)
    wins = sum(1 for e in eps if e.score >= WIN_SCORE)
    by_style: dict[str, list[float]] = {}
    by_side: dict[str, list[float]] = {}
    for e in eps:
        by_style.setdefault(e.spread_style, []).append(e.score)
        for s in e.entry_sides:
            by_side.setdefault(s, []).append(e.score)
    txt = f"STAT n={n}: win {100 * wins / n:.0f}%"
    if by_style:
        style, sc = max(by_style.items(), key=lambda kv: (sum(kv[1]) / len(kv[1]), len(kv[1])))
        txt += f", gaya terbaik {style} ({sum(sc) / len(sc):.2f})"
    if by_side:
        side, sc = max(by_side.items(), key=lambda kv: (sum(kv[1]) / len(kv[1]), len(kv[1])))
        txt += f", sisi terbaik {side} ({sum(sc) / len(sc):.2f})"
    return txt


def _episode_from_dict(raw: Any) -> BattleEpisode | None:
    if not isinstance(raw, dict) or not _EPISODE_FIELDS <= set(raw):
        return None
    try:
        data = {k: raw[k] for k in _EPISODE_FIELDS}
        for k in ("army_units", "entry_sides", "abilities_used", "spells_used"):
            data[k] = [str(x) for x in data[k]]
        data["score"] = float(data["score"])
        data["stage"] = int(data["stage"])
        data["stages_played"] = int(data["stages_played"])
        data["repairs"] = int(data["repairs"])
        return BattleEpisode(**data)
    except (TypeError, ValueError):
        return None


def safe_recall(memory: Any, mode: Mode, base: BaseAnalysis, army: list[ArmySlot], *,
                stage: int = 1, max_chars: int = RECALL_MAX_CHARS) -> str:
    """Panggil `memory.recall_for_prompt` tanpa pernah melempar error; "" kalau gagal/tidak ada."""
    recall = getattr(memory, "recall_for_prompt", None)
    if memory is None or not callable(recall):
        return ""
    try:
        text = recall(mode, base, army, stage=stage, max_chars=max_chars)
    except Exception as e:
        log.warning("memori taktik: recall gagal, lanjut tanpa memori: %s", e)
        return ""
    if not isinstance(text, str):
        return ""
    return text[:max_chars]
