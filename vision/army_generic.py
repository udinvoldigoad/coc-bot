"""Layer 2 flexible army-bar slot detection (language-free, template-independent).

Discovers filled army cards that were not matched by Layer 1 icon templates
(new troops, event troops, spells, heroes, clan castle / siege) while strictly
rejecting non-scouting screens and empty dashed slots.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from core.contracts import ArmySlot, BBox, Detection, ScreenProfile, UnitKind
from vision import config
from vision.matching import overlap
from vision.tools.auto_army import bottom_center

_KIND_PREFIX: dict[UnitKind, str] = {
    "troop": "unknown_troop",
    "spell": "unknown_spell",
    "hero": "unknown_hero",
    "clan_castle": "unknown_cc",
    "siege": "unknown_siege",
}


def _hsv_fraction(hsv: np.ndarray, bounds: tuple[tuple[int, int, int], tuple[int, int, int]]) -> float:
    if not hsv.size:
        return 0.0
    low, high = bounds
    return float(np.mean(cv2.inRange(hsv, low, high) > 0))


def detect_army_bar(image: np.ndarray, profile: ScreenProfile) -> tuple[bool, float]:
    """Verify the scouting/battle army bar's top divider line and measure bar brightness."""
    h, w = image.shape[:2]
    scale = profile.scale
    left_in, _, right_in, _ = profile.insets
    safe_w = w - left_in - right_in
    lx = max(0, left_in + int(safe_w * 0.05))
    rx = min(w, w - right_in - int(safe_w * 0.05))
    _, ty0 = bottom_center(profile, 0, config.FLEX_BAR_TOP)
    _, ty1 = bottom_center(profile, 0, config.FLEX_BAR_BOTTOM)
    ty0, ty1 = max(0, ty0), min(h, ty1)
    step = max(2, round(3 * scale))
    if rx - lx < 10 or ty1 - ty0 <= step:
        return False, 0.0

    top_gray = cv2.cvtColor(image[ty0:ty1, lx:rx], cv2.COLOR_BGR2GRAY).astype(np.float32)
    row_means = top_gray.mean(axis=1)
    row_stds = top_gray.std(axis=1)
    diffs = row_means[:-step] - row_means[step:]
    best_r = int(np.argmax(diffs))
    line_jump = float(diffs[best_r])
    col_edge = float((top_gray[best_r] - top_gray[best_r + step] > config.FLEX_BAR_COL_EDGE_DIFF).mean())
    row_std = float(row_stds[best_r])

    if (
        line_jump < config.FLEX_BAR_LINE_JUMP
        or col_edge < config.FLEX_BAR_COL_EDGE_FRAC
        or row_std > config.FLEX_BAR_ROW_MAX_STD
    ):
        return False, 0.0

    y_bg0 = min(h - 1, ty0 + best_r + step)
    y_bg1 = min(h, y_bg0 + max(2, round(config.FLEX_BAR_BG_STRIP_HEIGHT * scale)))
    bg_patch = image[y_bg0:y_bg1, lx:rx]
    if not bg_patch.size:
        return False, 0.0
    bg_v = float(np.median(cv2.cvtColor(bg_patch, cv2.COLOR_BGR2HSV)[:, :, 2]))
    return True, bg_v


def find_filled_cards(image: np.ndarray, profile: ScreenProfile, bg_v: float) -> list[BBox]:
    """Locate filled army cards via solid vertical/bottom frames and interior brightness.

    Empty dashed slots lack solid side/bottom borders and have dark translucent interiors
    matching the bar background, so they are rejected without hardcoding slot positions.
    """
    h, w = image.shape[:2]
    scale = profile.scale
    x0, y0 = bottom_center(profile, config.FLEX_CARD_SEARCH_LEFT, config.FLEX_CARD_BAND_TOP)
    x1, y1 = bottom_center(profile, config.FLEX_CARD_SEARCH_RIGHT, config.FLEX_CARD_BAND_BOTTOM)
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)

    w_px = max(10, round(config.FLEX_CARD_WIDTH * scale))
    if x1 - x0 <= w_px or y1 - y0 < 10:
        return []

    band = image[y0:y1, x0:x1]
    v = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
    band_h, band_w = v.shape

    vy0 = min(band_h - 1, max(0, round(config.FLEX_CARD_INNER_Y[0] * scale)))
    vy1 = min(band_h, max(vy0 + 1, round(config.FLEX_CARD_INNER_Y[1] * scale)))
    v_mid = v[vy0:vy1, :]

    d = max(1, round(2 * scale))
    d2 = 2 * d
    if band_w <= d2:
        return []

    v_l = v_mid[:, :-d2]
    v_r = v_mid[:, d2:]
    left_edge = np.zeros(band_w, dtype=np.float32)
    right_edge = np.zeros(band_w, dtype=np.float32)
    le = ((v_r - v_l > config.FLEX_CARD_EDGE_DIFF) & (v_r > config.FLEX_CARD_EDGE_BRIGHT)).mean(axis=0)
    re = ((v_l - v_r > config.FLEX_CARD_EDGE_DIFF) & (v_l > config.FLEX_CARD_EDGE_BRIGHT)).mean(axis=0)
    left_edge[d:d + len(le)] = le
    right_edge[d:d + len(re)] = re

    k = max(3, round(3 * scale) | 1)
    kernel = np.ones((1, k), np.uint8)
    le_max = cv2.dilate(left_edge.reshape(1, -1), kernel).ravel()
    re_max = cv2.dilate(right_edge.reshape(1, -1), kernel).ravel()

    v_thresh = max(config.FLEX_CARD_MIN_BRIGHT_VALUE, bg_v + config.FLEX_CARD_BG_VALUE_OFFSET)
    bright_frac = (v_mid > v_thresh).mean(axis=0)
    cs_bright = np.concatenate([[0.0], np.cumsum(bright_frac)])

    by0 = min(band_h - 1, max(0, round(config.FLEX_CARD_BOTTOM_BORDER_Y[0] * scale)))
    by1 = min(band_h, max(by0 + 1, round(config.FLEX_CARD_BOTTOM_BORDER_Y[1] * scale)))
    bot_dark = (v[by0:by1, :].min(axis=0) < config.FLEX_CARD_BOTTOM_DARK_VALUE).astype(np.float32)
    cs_bot = np.concatenate([[0.0], np.cumsum(bot_dark)])
    # A cloud veil lifts the black bottom border. Only accept that brighter
    # border with nearly continuous sides and a clearly filled interior.
    bot_haze = (v[by0:by1, :].min(axis=0) < config.FLEX_CARD_HAZE_BOTTOM_VALUE).astype(np.float32)
    cs_haze = np.concatenate([[0.0], np.cumsum(bot_haze)])

    pad = max(2, round(3 * scale))
    inner_span = max(1, w_px - 2 * pad)
    candidates: list[tuple[float, int, int]] = []
    for lx in range(0, band_w - w_px):
        rx = lx + w_px
        le_s = float(le_max[lx])
        re_s = float(re_max[rx])
        if le_s < config.FLEX_CARD_MIN_EDGE or re_s < config.FLEX_CARD_MIN_EDGE:
            continue
        inner_b = float((cs_bright[rx - pad] - cs_bright[lx + pad]) / inner_span)
        if inner_b < config.FLEX_CARD_MIN_INNER_BRIGHT:
            continue
        bot_d = float((cs_bot[rx - pad] - cs_bot[lx + pad]) / inner_span)
        if bot_d < config.FLEX_CARD_MIN_BOTTOM_DARK:
            haze_d = float((cs_haze[rx - pad] - cs_haze[lx + pad]) / inner_span)
            if (min(le_s, re_s) < config.FLEX_CARD_HAZE_MIN_EDGE
                or inner_b < config.FLEX_CARD_HAZE_MIN_INNER_BRIGHT
                or haze_d < config.FLEX_CARD_MIN_BOTTOM_DARK):
                continue
        candidates.append((le_s + re_s + inner_b + bot_d, lx, rx))

    kept: list[tuple[float, int, int]] = []
    max_ov = config.FLEX_CARD_NMS_OVERLAP * w_px
    for cand in sorted(candidates, key=lambda item: item[0], reverse=True):
        _, lx, rx = cand
        if all(min(rx, krx) - max(lx, klx) <= max_ov for _, klx, krx in kept):
            kept.append(cand)
    kept.sort(key=lambda item: item[1])

    _, card_top = bottom_center(profile, 0, config.FLEX_CARD_TOP)
    _, card_bot = bottom_center(profile, 0, config.FLEX_CARD_BOTTOM)
    card_top = max(0, card_top)
    card_h = max(1, min(h, card_bot) - card_top)
    return [BBox(x0 + lx, card_top, rx - lx, card_h) for _, lx, rx in kept]


def overlaps_existing(card: BBox, used: list[BBox]) -> bool:
    """True when `card` occupies the same army-bar column as an already-detected slot."""
    cx = card.center[0]
    for prev in used:
        if overlap(card, prev) > config.NMS_IOU:
            return True
        if prev.x <= cx < prev.x + prev.w or card.x <= prev.center[0] < card.x + card.w:
            return True
        horiz = min(card.x + card.w, prev.x + prev.w) - max(card.x, prev.x)
        if horiz > config.FLEX_L1_HORIZONTAL_OVERLAP * min(card.w, prev.w):
            return True
    return False


def artwork_ready(artwork: np.ndarray) -> bool:
    """Share readiness between template and generic cards, including cloud fade."""
    if not artwork.size:
        return False
    saturation = cv2.cvtColor(artwork, cv2.COLOR_BGR2HSV)[:, :, 1]
    return (float(np.median(saturation)) >= config.READY_SATURATION
            or float(np.percentile(saturation, 75)) >= max(
                config.READY_SATURATION, config.READY_SATURATION_P75))


def card_ready(image: np.ndarray, profile: ScreenProfile, card: BBox) -> bool:
    """Evaluate card saturation on the unit artwork window (matches Layer 1 readiness)."""
    h, w = image.shape[:2]
    inset = max(1, round(config.AUTO_ICON_INSET * profile.scale))
    _, icon_top = bottom_center(profile, 0, config.AUTO_ICON_TOP)
    _, icon_bot = bottom_center(profile, 0, config.AUTO_ICON_BOTTOM)
    x0 = max(0, card.x + inset)
    x1 = min(w, card.x + card.w - inset)
    y0 = max(0, icon_top)
    y1 = min(h, icon_bot)
    if x1 <= x0 or y1 <= y0:
        return False
    return artwork_ready(image[y0:y1, x0:x1])


def _card_features(image: np.ndarray, card: BBox) -> dict[str, float]:
    h, w = image.shape[:2]
    x0, y0 = max(0, card.x), max(0, card.y)
    x1, y1 = min(w, card.x + card.w), min(h, card.y + card.h)
    crop = image[y0:y1, x0:x1]
    if not crop.size:
        return {
            "hdr_blue": 0.0, "hdr_purple": 0.0, "cc_cyan": 0.0, "lower_cyan": 0.0,
            "br_green": 0.0, "hr_white": 0.0, "hr_dark": 0.0,
        }
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ch, cw = hsv.shape[:2]

    hdr = hsv[int(ch * 0.03):max(1, int(ch * 0.21)), int(cw * 0.05):max(1, int(cw * 0.95))]
    top_half = hsv[int(ch * 0.05):max(1, int(ch * 0.55)), int(cw * 0.08):max(1, int(cw * 0.92))]
    br = hsv[int(ch * 0.68):max(1, int(ch * 0.95)), int(cw * 0.42):max(1, int(cw * 0.95))]
    hr = hsv[int(ch * 0.02):max(1, int(ch * 0.22)), int(cw * 0.45):max(1, int(cw * 0.95))]
    lower = hsv[int(ch * 0.65):max(1, int(ch * 0.95)), int(cw * 0.05):max(1, int(cw * 0.95))]

    hr_white = float(
        np.mean((hr[:, :, 1] <= config.FLEX_COUNT_GLYPH_WHITE_S) & (hr[:, :, 2] >= config.FLEX_COUNT_GLYPH_WHITE_V))
    ) if hr.size else 0.0
    hr_dark = float(np.mean(hr[:, :, 2] < config.FLEX_COUNT_GLYPH_DARK_V)) if hr.size else 0.0

    return {
        "hdr_blue": _hsv_fraction(hdr, config.FLEX_TROOP_HDR_HSV),
        "hdr_purple": _hsv_fraction(hdr, config.FLEX_SPELL_HDR_HSV),
        "cc_cyan": _hsv_fraction(top_half, config.FLEX_CC_CYAN_HSV),
        "lower_cyan": _hsv_fraction(lower, config.FLEX_CC_CYAN_HSV),
        "br_green": _hsv_fraction(br, config.FLEX_CC_SWAP_GREEN_HSV),
        "hr_white": hr_white,
        "hr_dark": hr_dark,
    }


def _is_clan_castle(feats: dict[str, float]) -> bool:
    if feats["cc_cyan"] >= config.FLEX_CC_CYAN_MIN:
        return True
    return (
        feats["cc_cyan"] >= config.FLEX_CC_COMBO_CYAN_MIN
        and (feats["br_green"] >= config.FLEX_CC_COMBO_GREEN_MIN
             or feats["lower_cyan"] >= config.FLEX_CC_LOWER_CYAN_MIN)
        and feats["hdr_purple"] < config.FLEX_CC_MAX_SPELL_HDR
    )


def _has_count_glyph(feats: dict[str, float]) -> bool:
    return (
        feats["hr_white"] >= config.FLEX_COUNT_GLYPH_WHITE_MIN
        and feats["hr_dark"] >= config.FLEX_COUNT_GLYPH_DARK_MIN
    )


def _classify_counted_kind(feats: dict[str, float], center_x: int, hero_max_x: int | None) -> UnitKind:
    if feats["hdr_purple"] >= config.FLEX_HDR_COLOR_MIN and feats["hdr_purple"] > feats["hdr_blue"]:
        return "spell"
    if feats["hdr_blue"] >= config.FLEX_HDR_COLOR_MIN and feats["hdr_blue"] > feats["hdr_purple"]:
        return "troop"
    if hero_max_x is not None and center_x > hero_max_x:
        return "spell"
    return "troop"


def detect_generic_slots(
    image: np.ndarray,
    profile: ScreenProfile,
    region: BBox,
    used: list[BBox],
    known_slots: list[ArmySlot],
    read_count: Callable[[np.ndarray, ScreenProfile, BBox], int | None],
    diagnostics: list[str],
    detections: list[Detection],
) -> list[ArmySlot]:
    """Discover and classify army-bar cards not covered by Layer 1 template matches."""
    bar_ok, bg_v = detect_army_bar(image, profile)
    if not bar_ok:
        return []

    candidates = [card for card in find_filled_cards(image, profile, bg_v) if not overlaps_existing(card, used)]
    if not candidates:
        return []

    count_h = max(1, round(config.ARMY_COUNT_HEIGHT * profile.scale))
    prepared: list[tuple[BBox, int | None, dict[str, float]]] = []
    for card in candidates:
        count_region = BBox(card.x, region.y, card.w, count_h)
        count = read_count(image, profile, count_region)
        feats = _card_features(image, card)
        prepared.append((card, count, feats))

    # Determine rightmost hero/CC anchor for classifying light-header cards (e.g. event troops/spells).
    anchor_xs = [s.slot_pos[0] for s in known_slots if s.kind in {"hero", "clan_castle", "siege"}]
    for card, count, feats in prepared:
        if count is None and (_is_clan_castle(feats) or not _has_count_glyph(feats)):
            anchor_xs.append(card.center[0])
    hero_max_x = max(anchor_xs) if anchor_xs else None

    counters: dict[UnitKind, int] = {}
    extra_slots: list[ArmySlot] = []
    for card, count, feats in prepared:
        if count is not None and count > 0:
            kind = _classify_counted_kind(feats, card.center[0], hero_max_x)
            resolved_count: int | None = count
        elif _is_clan_castle(feats):
            kind = "clan_castle"
            resolved_count = 1
        elif _has_count_glyph(feats):
            kind = _classify_counted_kind(feats, card.center[0], hero_max_x)
            resolved_count = None
        else:
            kind = "hero"
            resolved_count = 1

        counters[kind] = counters.get(kind, 0) + 1
        name = f"{_KIND_PREFIX[kind]}_{counters[kind]}"
        if resolved_count is None:
            diagnostics.append(f"Jumlah {name} tidak terbaca; slot tidak ready.")

        colorful = card_ready(image, profile, card)
        ready = resolved_count is not None and resolved_count > 0 and colorful
        extra_slots.append(
            ArmySlot(
                name=name,
                kind=kind,
                count=resolved_count or 0,
                slot_pos=card.center,
                ready=ready,
                ability_ready=None,
            )
        )
        detections.append(Detection(f"{kind}:{name}", card, 1.0))
    return extra_slots
