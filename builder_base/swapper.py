"""Swap troop pra-serangan Builder Base (T56): adaptasi komposisi army ke base musuh.

Di layar scouting Stage 1 tiap kartu camp punya tombol hijau ``↑↓``: tap -> popup pemilih
troop -> tap troop pengganti. Stage 2 tidak punya tombol ini, hero tidak bisa di-swap.

Alur:
1. ``analyze_base_threats``: skor ancaman udara vs darat dari defense katalog (+ memori).
2. ``plan_bb_swaps``: rekomendasi swap per camp (air_heavy / ground_heavy / balanced).
3. ``execute_bb_swaps``: dry-run / belum dikalibrasi -> HANYA log (0 tap, 0 screenshot).
   Live + kalibrasi (``calibrated=True`` DAN ``manifest.json`` ber-``approved: true`` di
   ``BB_SWAP_TEMPLATE_DIR``): tap ``↑↓`` -> screenshot -> cocokkan template ikon troop target
   di region popup (multi-skala, ``>= BB_SWAP_MATCH_THRESHOLD``) -> tap troop; tidak ketemu
   -> tap titik dismiss netral (kalau ada) dan swap dibatalkan, TIDAK PERNAH tap buta.

Format ``templates/swap/manifest.json`` (koordinat referensi 2400x1080)::

    {"approved": true,
     "popup_region": [x, y, w, h],
     "dismiss": [x, y],
     "targets": {"baby_dragon": "baby_dragon.png", "boxer_giant": "boxer_giant.png", ...}}

Template berupa crop IKON troop tanpa teks (bebas bahasa game).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Literal

import cv2
import numpy as np

from core.contracts import ArmySlot, BaseAnalysis, ScreenProfile

from .catalog import lookup_bb_building, lookup_bb_unit

log = logging.getLogger(__name__)

# ---------- Konstanta (sengaja di sini, bukan builder_base/config.py) ----------

BB_SWAP_CALIBRATED: bool = True
BB_SWAP_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates" / "swap"
BB_SWAP_MANIFEST = "manifest.json"
BB_SWAP_BUTTON_REL = (0.68, 0.77)        # pusat tombol hijau ↑↓ di dalam bbox kartu Stage 1
BB_SWAP_CARD_SIZE_REF = (132, 184)       # ukuran kartu camp di layar referensi 2400x1080
BB_SWAP_MATCH_THRESHOLD = 0.80
BB_SWAP_SETTLE_S = 0.6                   # jeda animasi popup sebelum screenshot
BB_SWAP_MAX_PER_BATTLE = 2
BB_SWAP_AIR_OVER_GROUND = 1.25           # air_threat > ground * ini -> ground_heavy
BB_SWAP_GROUND_OVER_AIR = 2.0            # tanpa Crusher: ground > air * ini (+ minimal) -> air_heavy
BB_SWAP_GROUND_MIN_THREAT = 4.0
BB_SWAP_MEMORY_MIN_EPISODES = 2
BB_SWAP_MEMORY_BIAS = 0.15               # selisih skor rata-rata memori yang dianggap berarti

TANKS = frozenset({"boxer_giant", "power_pekka"})
GROUND_HEAVY_TARGETS = ("boxer_giant", "cannon_cart")
AIR_HEAVY_TARGET = "baby_dragon"
AIR_HEAVY_SOURCES = ("raged_barbarian", "sneaky_archer", "bomber")  # urutan prioritas swap ke udara
_DPS_ROLES = frozenset({"ranged_dps", "air_dps", "swarm"})

Style = Literal["air_heavy", "ground_heavy", "balanced"]


@dataclass(frozen=True)
class BaseThreatProfile:
    air_threat: float
    ground_threat: float
    crusher_count: int
    air_defense_count: int
    recommended_style: Style
    reason: str


@dataclass(frozen=True)
class TroopSwapAction:
    slot_index: int
    from_unit: str
    to_unit: str
    reason: str


@dataclass(frozen=True)
class SwapPlan:
    profile: BaseThreatProfile
    swaps: list[TroopSwapAction] = field(default_factory=list)
    executed: bool = False
    skipped_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------- Analisis ancaman ----------

def _memory_bias(memory: Any) -> tuple[float, str]:
    """(air_avg - ground_avg) skor episode builder dari memori; 0 bila data kurang/error."""
    try:
        episodes = list(getattr(memory, "episodes", None) or [])
    except Exception:  # noqa: BLE001 - memori tidak boleh memutus scouting
        return 0.0, ""
    air, ground = [], []
    for ep in episodes:
        if getattr(ep, "mode", None) != "builder":
            continue
        units = [_canon(u) for u in (getattr(ep, "army_units", None) or [])]
        n_air = sum(1 for u in units if _is_air(u))
        score = getattr(ep, "score", None)
        if not isinstance(score, (int, float)) or not units:
            continue
        (air if n_air * 2 > len(units) else ground).append(float(score))
    if len(air) < BB_SWAP_MEMORY_MIN_EPISODES or len(ground) < BB_SWAP_MEMORY_MIN_EPISODES:
        return 0.0, ""
    diff = sum(air) / len(air) - sum(ground) / len(ground)
    if abs(diff) < BB_SWAP_MEMORY_BIAS:
        return 0.0, ""
    return diff, f"memori: army udara {'lebih' if diff > 0 else 'kurang'} sukses ({diff:+.2f})"


def analyze_base_threats(base: BaseAnalysis, memory: Any = None) -> BaseThreatProfile:
    """Total threat_air / threat_ground defense katalog -> gaya army yang disarankan."""
    air = ground = 0.0
    crushers = air_defs = 0
    for d in getattr(base, "defenses", None) or []:
        info = lookup_bb_building(getattr(d, "label", None))
        if info is None:
            continue
        air += info.threat_air
        ground += info.threat_ground
        crushers += info.name == "crusher"
        air_defs += info.name in ("air_bombs", "firecrackers")
    bias, mem_reason = _memory_bias(memory) if memory is not None else (0.0, "")

    reasons = [f"air={air:g} ground={ground:g} crusher={crushers} anti_air={air_defs}"]
    heavy_ground = ground >= BB_SWAP_GROUND_MIN_THREAT and ground > air * BB_SWAP_GROUND_OVER_AIR
    if air_defs <= 1 and (crushers or heavy_ground):
        style: Style = "air_heavy"
        reasons.append("pertahanan darat berat, anti-udara tipis")
    elif air > ground * BB_SWAP_AIR_OVER_GROUND:
        style = "ground_heavy"
        reasons.append("pertahanan udara berat (Air Bombs/Firecrackers/Roaster)")
    else:
        style = "balanced"
        reasons.append("ancaman seimbang")
    if bias and style == "balanced":
        style = "air_heavy" if bias > 0 else "ground_heavy"
    if mem_reason:
        reasons.append(mem_reason)
    return BaseThreatProfile(air, ground, crushers, air_defs, style, "; ".join(reasons))


# ---------- Rencana swap ----------

def _canon(name: str | None) -> str:
    info = lookup_bb_unit(name)
    return info.name if info is not None else (name or "")


def _is_air(name: str) -> bool:
    info = lookup_bb_unit(name)
    return info is not None and info.movement == "air"


def _role(name: str) -> str | None:
    info = lookup_bb_unit(name)
    return info.role if info is not None else None


def plan_bb_swaps(base: BaseAnalysis, army: list[ArmySlot], *, stage: int = 1, memory: Any = None) -> SwapPlan:
    """Rekomendasi swap camp troop Stage 1 (hero & Stage 2 tidak pernah di-swap), maks
    `BB_SWAP_MAX_PER_BATTLE`. Hanya ke 7 troop popup terkalibrasi.

    - air_heavy: tank ekstra (sisakan 1), raged_barbarian, sneaky_archer, bomber (kalau masih
      ada tank) -> baby_dragon.
    - ground_heavy: baby_dragon ekstra, beta_minion, sneaky_archer, raged_barbarian -> tank /
      cannon_cart; tank >= 3 -> cannon_cart.
    - balanced: tanpa tank -> DPS duplikat (atau raged_barbarian) jadi boxer_giant; bomber
      duplikat -> cannon_cart/baby_dragon; semua tank -> cannon_cart + baby_dragon.
    """
    profile = analyze_base_threats(base, memory)
    if stage != 1:
        return SwapPlan(profile, [], skipped_reason="stage_2_no_swap")
    camps = [(i, _canon(s.name)) for i, s in enumerate(army or []) if s.kind == "troop"]
    names = [n for _, n in camps]
    swaps: list[TroopSwapAction] = []

    def add(i: int, frm: str, to: str, why: str) -> None:
        if len(swaps) < BB_SWAP_MAX_PER_BATTLE and frm != to and all(s.slot_index != i for s in swaps):
            swaps.append(TroopSwapAction(i, army[i].name, to, why))
            names[[c for c, _ in camps].index(i)] = to

    def tanks() -> int:
        return sum(1 for n in names if n in TANKS)

    style = profile.recommended_style
    if style == "air_heavy":
        why = f"base anti-darat berat ({profile.reason}): perbanyak {AIR_HEAVY_TARGET}"
        for i, n in reversed(camps):  # camp terakhir duluan, tank pertama dipertahankan
            if n == "boxer_giant" and tanks() > 1:
                add(i, n, AIR_HEAVY_TARGET, why)
        # Swarm (raged_barbarian) paling rapuh vs Crusher -> lalu sneaky_archer -> bomber
        # (tembok tak relevan untuk udara; hanya kalau masih ada tank yang memimpin).
        for weak in AIR_HEAVY_SOURCES:
            for i, n in camps:
                if n == weak and (weak != "bomber" or tanks() >= 1):
                    add(i, n, AIR_HEAVY_TARGET, why)
    elif style == "ground_heavy":
        why = f"base anti-udara berat ({profile.reason}): perbanyak tank + cannon_cart"
        dragons = [i for i, n in camps if n == AIR_HEAVY_TARGET]
        minions = [i for i, n in camps if n == "beta_minion"]
        bombers = [i for i, n in camps if n == "bomber"]
        cands = ((dragons[1:] if len(dragons) >= 2 else []) + minions
                 + [i for i, n in camps if n == "sneaky_archer"]
                 + [i for i, n in camps if n == "raged_barbarian"]
                 + (bombers[1:] if len(bombers) >= 2 else []))
        for i in cands:
            to = "boxer_giant" if tanks() == 0 else (
                "cannon_cart" if "cannon_cart" not in names else "boxer_giant")
            add(i, names[[c for c, _ in camps].index(i)], to, why)
        if tanks() >= 3:
            for i, n in reversed(camps):
                if n == "boxer_giant" and tanks() > 2:
                    add(i, n, "cannon_cart", why)
    elif tanks() == 0:
        counts: dict[str, int] = {}
        for n in names:
            counts[n] = counts.get(n, 0) + 1
        for i, n in reversed(camps):
            if counts.get(n, 0) >= 2 and _role(n) in _DPS_ROLES:
                add(i, n, "boxer_giant", "army tanpa tank: camp DPS duplikat jadi boxer_giant")
                break
        if not swaps:
            for i, n in reversed(camps):
                if n == "raged_barbarian":
                    add(i, n, "boxer_giant", "army tanpa tank: raged_barbarian (swarm rapuh) jadi boxer_giant")
                    break
    elif sum(1 for n in names if n == "bomber") >= 2:
        why = "bomber duplikat: 1 camp wall breaker cukup, sisanya jadi DPS"
        for i, n in reversed(camps):
            if n == "bomber" and sum(1 for m in names if m == "bomber") > 1:
                add(i, n, "cannon_cart" if "cannon_cart" not in names else AIR_HEAVY_TARGET, why)
    elif tanks() >= 3 and sum(1 for n in names if _role(n) in _DPS_ROLES) == 0:
        why = f"army terlalu penuh tank ({tanks()}/{len(camps)}): tambah cannon_cart + {AIR_HEAVY_TARGET}"
        for i, n in reversed(camps):
            if n == "boxer_giant" and tanks() > 2:
                to = "cannon_cart" if "cannon_cart" not in names else AIR_HEAVY_TARGET
                add(i, n, to, why)
    return SwapPlan(profile, swaps)


# ---------- Eksekusi swap ----------

def load_swap_manifest(template_dir: Path = BB_SWAP_TEMPLATE_DIR) -> dict | None:
    """``manifest.json`` ber-``approved: true`` + template target yang ada; else None."""
    path = Path(template_dir) / BB_SWAP_MANIFEST
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("approved") is not True:
        return None
    targets = data.get("targets")
    region = data.get("popup_region")
    if not isinstance(targets, dict) or not targets or not (isinstance(region, list) and len(region) == 4):
        return None
    return data


def swap_button_pos(slot: ArmySlot, profile: ScreenProfile) -> tuple[int, int]:
    """Posisi tombol ``↑↓`` di kartu camp (bbox kartu berpusat di ``slot_pos``)."""
    w = BB_SWAP_CARD_SIZE_REF[0] * profile.scale
    h = BB_SWAP_CARD_SIZE_REF[1] * profile.scale
    x0, y0 = slot.slot_pos[0] - w / 2, slot.slot_pos[1] - h / 2
    return round(x0 + BB_SWAP_BUTTON_REL[0] * w), round(y0 + BB_SWAP_BUTTON_REL[1] * h)


def _ref_rect(profile: ScreenProfile, rect: list[int]) -> tuple[int, int, int, int]:
    x, y, w, h = rect
    x0, y0 = profile.to_screen((x, y))
    x1, y1 = profile.to_screen((x + w, y + h))
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def match_in_region(frame: np.ndarray, template: np.ndarray, region: tuple[int, int, int, int],
                    profile: ScreenProfile) -> tuple[float, tuple[int, int] | None]:
    """Template matching multi-skala di region layar; (skor terbaik, pusat match di layar)."""
    x0, y0, x1, y1 = region
    h_img, w_img = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w_img, x1), min(h_img, y1)
    roi = frame[y0:y1, x0:x1]
    best, center = -1.0, None
    for s in profile.template_scales():
        tpl = cv2.resize(template, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        th, tw = tpl.shape[:2]
        if th < 4 or tw < 4 or th > roi.shape[0] or tw > roi.shape[1]:
            continue
        res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score > best:
            best, center = float(score), (x0 + loc[0] + tw // 2, y0 + loc[1] + th // 2)
    return best, center


def execute_bb_swaps(device: Any, vision: Any, swap_plan: SwapPlan, army: list[ArmySlot], *,
                     dry_run: bool = True, swap_template_dir: Path = BB_SWAP_TEMPLATE_DIR,
                     calibrated: bool | None = None, image: Any = None,
                     sleep: Callable[[float], None] = time.sleep) -> tuple[SwapPlan, list[ArmySlot], Any]:
    """Jalankan swap; return (plan dengan status, army terbaru, frame terbaru).

    Tanpa swap / dry-run / belum dikalibrasi: 0 tap, 0 screenshot, army & ``image`` tetap.
    """
    if not swap_plan.swaps:
        return swap_plan, army, image
    desc = ", ".join(f"#{s.slot_index} {s.from_unit}->{s.to_unit}" for s in swap_plan.swaps)
    if dry_run:
        log.info("Rekomendasi swap BB (dry-run, %d swap): %s", len(swap_plan.swaps), desc)
        return replace(swap_plan, executed=False, skipped_reason="dry_run"), army, image
    calibrated = BB_SWAP_CALIBRATED if calibrated is None else calibrated
    manifest = load_swap_manifest(swap_template_dir) if calibrated else None
    if manifest is None:
        log.info("Rekomendasi swap BB tercatat (%d swap), eksekusi live menunggu kalibrasi 1 screenshot "
                 "popup swap", len(swap_plan.swaps))
        return replace(swap_plan, executed=False, skipped_reason="swap_uncalibrated"), army, image

    w, h = device.screen_size()
    profile = ScreenProfile(screen_size=(w, h))
    region = _ref_rect(profile, manifest["popup_region"])
    dismiss = manifest.get("dismiss")
    done = 0
    for sw in swap_plan.swaps:
        tpl_name = manifest["targets"].get(sw.to_unit)
        tpl = cv2.imread(str(Path(swap_template_dir) / tpl_name)) if isinstance(tpl_name, str) else None
        if tpl is None or not 0 <= sw.slot_index < len(army):
            log.warning("Swap BB %s->%s dilewati: template/slot tidak ada", sw.from_unit, sw.to_unit)
            continue
        device.tap(*swap_button_pos(army[sw.slot_index], profile))
        sleep(BB_SWAP_SETTLE_S)
        frame = device.screenshot()
        score, center = match_in_region(frame, tpl, region, profile)
        if center is not None and score >= BB_SWAP_MATCH_THRESHOLD:
            device.tap(*center)
            done += 1
            log.info("Swap BB #%d %s->%s (skor %.2f)", sw.slot_index, sw.from_unit, sw.to_unit, score)
        else:
            log.warning("Swap BB %s->%s batal: ikon target tidak ketemu (skor %.2f)", sw.from_unit,
                        sw.to_unit, score)
            if isinstance(dismiss, list) and len(dismiss) == 2:
                device.tap(*profile.to_screen((int(dismiss[0]), int(dismiss[1]))))
        sleep(BB_SWAP_SETTLE_S)
    if done == 0:
        return replace(swap_plan, executed=False, skipped_reason="swap_target_not_found"), army, image
    image = device.screenshot()
    new_army = vision.detect_army(image)
    reason = None if done == len(swap_plan.swaps) else f"partial_{done}_of_{len(swap_plan.swaps)}"
    return replace(swap_plan, executed=True, skipped_reason=reason), new_army, image
