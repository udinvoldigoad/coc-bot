"""OpenCV Builder Base implementation of `core.contracts.Vision`.

Reuses:
- `vision.boundary.analyze_boundary` for legacy/HV fixture boundaries; real
  BB 2.0 cave frames use the dedicated outer-corridor detector.
- `vision.army_generic` (`detect_army_bar`, `find_filled_cards`, `card_ready`)
  plus digit `TemplateMatcher` (`count_digit` / `loot_digit`) from `vision/templates/`.

Builder Base adaptations:
- Real BB 2.0 divider/card layout, single-unit camp indices, gray dead camps.
- No loot filter (`Loot(0, 0, 0)`).
- No spells, clan castle, or siege machines: approved real portraits identify
  troops/heroes; unmatched cards retain `unknown_troop_*` / `unknown_hero_*`.
- Duplicate camps have unique numeric suffixes so every camp can be addressed.
- `ability_ready` is evaluated conservatively on `hero` slots only (`None` when
  uncalibrated, `bool` when calibrated or explicitly requested via helper).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from core.contracts import (
    ArmySlot,
    BaseAnalysis,
    BBox,
    Corner,
    Detection,
    Image,
    Loot,
    ScreenProfile,
)
from vision import config as vision_config
from vision.army_generic import (
    _card_features,
    _has_count_glyph,
    _is_clan_castle,
    card_ready,
    detect_army_bar,
    find_filled_cards,
    overlaps_existing,
)
from vision.boundary import analyze_boundary
from vision.buildings import hud_rectangles
from vision.matching import Template, TemplateMatcher, nms, overlap
from vision.tools.auto_army import bottom_center
from vision.tools.crop_templates import read_image

from . import ui_config
from . import config as bb_config
from .boundary import analyze_bb_boundary, is_bb_cave
from .catalog import lookup_bb_building, lookup_bb_unit
from .config import BB_MAX_HERO_SLOTS
from .contracts import BBStage
from .screen_state import BBScreenStateDetector

_BB_UNIT_CATEGORIES: frozenset[str] = frozenset({"troop", "hero"})
_BB_ARTWORK_Y = (932, 1006)  # reference, excluding header, level and swap controls


@dataclass(frozen=True)
class _BBBuildingTemplate:
    label: str
    is_hall: bool
    gray: np.ndarray
    threshold: float


def ability_glow_fraction(image: np.ndarray, profile: ScreenProfile, card: BBox) -> float:
    """Fraction of pixels on the outer card border matching the BB ability-ready glow HSV."""
    h, w = image.shape[:2]
    x0, y0 = max(0, card.x), max(0, card.y)
    x1, y1 = min(w, card.x + card.w), min(h, card.y + card.h)
    crop = image[y0:y1, x0:x1]
    if crop.shape[0] < 4 or crop.shape[1] < 4:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    bw = max(2, round(ui_config.BB_ABILITY_BORDER_WIDTH_REF * profile.scale))
    bw = min(bw, crop.shape[0] // 2, crop.shape[1] // 2)
    border_mask = np.zeros(hsv.shape[:2], dtype=bool)
    border_mask[:bw, :] = True
    border_mask[-bw:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True
    glow = cv2.inRange(hsv, ui_config.BB_ABILITY_GLOW_HSV_LOW, ui_config.BB_ABILITY_GLOW_HSV_HIGH) > 0
    return float(glow[border_mask].mean()) if border_mask.any() else 0.0


def detect_ability_ready(
    img: np.ndarray,
    profile: ScreenProfile,
    card: BBox,
    *,
    calibrated: bool | None = None,
) -> bool | None:
    """Conservatively estimate active-ability readiness on a BB army-bar card.

    Returns `None` when `calibrated` (defaulting to `ui_config.BB_ABILITY_CALIBRATED`)
    is `False` or the card crop is invalid, preventing false positives/negatives
    before real mid-battle BB frames are calibrated. When `calibrated=True`,
    returns `True` iff border glow meets `BB_ABILITY_GLOW_MIN_FRAC`.
    """
    h, w = img.shape[:2]
    x0, y0 = max(0, card.x), max(0, card.y)
    x1, y1 = min(w, card.x + card.w), min(h, card.y + card.h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    is_cal = getattr(ui_config, "BB_ABILITY_CALIBRATED", False) if calibrated is None else calibrated
    if not is_cal:
        return None
    return ability_glow_fraction(img, profile, card) >= ui_config.BB_ABILITY_GLOW_MIN_FRAC


def _load_bb_building_templates(buildings_dir: Path) -> list[_BBBuildingTemplate]:
    manifest_path = Path(buildings_dir) / ui_config.BB_MANIFEST_NAME
    if not manifest_path.is_file():
        return []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if manifest.get("approved") is not True:
        return []

    root = Path(buildings_dir).resolve()
    loaded: list[_BBBuildingTemplate] = []
    for record in manifest.get("templates", []):
        if not isinstance(record, dict) or record.get("approved") is not True:
            continue
        rel = record.get("path")
        label = record.get("label")
        expected_sha = record.get("sha256")
        if not isinstance(rel, str) or not isinstance(label, str) or not label.strip():
            continue
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            continue
        raw = path.read_bytes()
        if not isinstance(expected_sha, str) or hashlib.sha256(raw).hexdigest() != expected_sha:
            continue
        gray = cv2.cvtColor(read_image(path), cv2.COLOR_BGR2GRAY)
        if float(gray.std()) < 1.0:
            continue
        info = lookup_bb_building(label)
        cat = record.get("category")
        is_hall = (info is not None and info.name == "builder_hall") or cat == "town_hall"
        is_def = (
            info is not None and info.category in {"anti_ground", "anti_air", "dual_defense"}
        ) or cat == "defense"
        if not (is_hall or is_def):
            continue
        threshold = float(record.get("threshold", ui_config.BB_BUILDING_MATCH_THRESHOLD))
        if not 0.0 < threshold <= 1.0:
            continue
        loaded.append(_BBBuildingTemplate(label=label, is_hall=is_hall, gray=gray, threshold=threshold))
    return loaded


def _load_bb_unit_matcher(directory: Path) -> TemplateMatcher:
    """Load only explicitly approved, hash-verified BB portrait crops.

    The BB manifest is its own approval catalog, unlike HV's separate labels.json.
    Keep matching in TemplateMatcher so scaling and grayscale dead cards agree.
    """
    matcher = TemplateMatcher(directory / "army")
    path = directory / ui_config.BB_MANIFEST_NAME
    if not path.is_file():
        return matcher
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return matcher
    if manifest.get("approved") is not True:
        return matcher
    root = directory.resolve()
    for record in manifest.get("templates", []):
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            continue
        if record.get("approved") is not True or record.get("category") not in _BB_UNIT_CATEGORIES:
            continue
        crop_path = (root / record["path"]).resolve()
        if not crop_path.is_relative_to(root) or not crop_path.is_file():
            continue
        if hashlib.sha256(crop_path.read_bytes()).hexdigest() != record.get("sha256"):
            continue
        gray = cv2.cvtColor(read_image(crop_path), cv2.COLOR_BGR2GRAY)
        threshold = float(record.get("threshold", 0.80))
        if gray.std() < 1 or not 0 < threshold <= 1 or max(gray.shape) > 100:
            continue
        matcher.templates.append(Template(record["name"], record["label"], record["category"], gray, threshold))
    return matcher


class BBVision:
    """Builder Base vision adapter implementing `core.contracts.Vision`."""

    def __init__(
        self,
        bb_template_dir: Path = ui_config.BB_TEMPLATE_DIR,
        digit_template_dir: Path = vision_config.TEMPLATE_DIR,
        profile: ScreenProfile | None = None,
        screen_detector: BBScreenStateDetector | None = None,
    ) -> None:
        self.bb_template_dir = Path(bb_template_dir)
        self.digit_matcher = TemplateMatcher(digit_template_dir)
        has_bb_catalog = (
            (self.bb_template_dir / ui_config.BB_MANIFEST_NAME).is_file()
            or (self.bb_template_dir / ui_config.BB_LABELS_NAME).is_file()
        )
        self.bb_unit_matcher = _load_bb_unit_matcher(self.bb_template_dir) if has_bb_catalog else None
        self._building_templates = _load_bb_building_templates(self.bb_template_dir / "buildings")
        self.profile = profile
        self.screen_detector = screen_detector
        self._lazy_screen_detector: BBScreenStateDetector | None = None
        self.diagnostics: list[str] = []
        self.detections: list[Detection] = []

    def _profile(self, image: Image) -> ScreenProfile:
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or not image.size
        ):
            raise ValueError("BBVision membutuhkan gambar BGR uint8 HxWx3, bukan frame kosong.")
        size = (image.shape[1], image.shape[0])
        if self.profile is not None and self.profile.screen_size != size:
            raise ValueError("Ukuran screenshot berbeda dari ScreenProfile device.")
        return self.profile or ScreenProfile(size)

    @staticmethod
    def _army_region(profile: ScreenProfile) -> BBox:
        left, top = bottom_center(profile, vision_config.ARMY_LEFT, vision_config.ARMY_TOP)
        right, bottom = bottom_center(
            profile,
            profile.reference_size[0] - vision_config.ARMY_RIGHT_MARGIN,
            vision_config.ARMY_BOTTOM,
        )
        return BBox(left, top, max(1, right - left), max(1, bottom - top))

    @staticmethod
    def _army_icon_region(profile: ScreenProfile) -> BBox:
        left, top = bottom_center(
            profile, vision_config.ARMY_LEFT, vision_config.ARMY_ICON_SEARCH_TOP
        )
        right, bottom = bottom_center(
            profile,
            profile.reference_size[0] - vision_config.ARMY_RIGHT_MARGIN,
            vision_config.ARMY_ICON_SEARCH_BOTTOM,
        )
        return BBox(left, top, max(1, right - left), max(1, bottom - top))

    def _number(
        self, image: np.ndarray, profile: ScreenProfile, region: BBox, category: str
    ) -> int | None:
        if not self.digit_matcher.has_category(category):
            return None
        found = self.digit_matcher.find(image, profile, {category}, region)
        digits = sorted((d for _, d in found), key=lambda d: d.bbox.x)
        self.detections.extend(digits)
        if not digits:
            return None
        if any(
            a.bbox.x + a.bbox.w > b.bbox.x + vision_config.DIGIT_MAX_OVERLAP * profile.scale
            for a, b in zip(digits, digits[1:])
        ):
            return None

        x, y = max(0, region.x), max(0, region.y)
        right = min(image.shape[1], region.x + region.w)
        bottom = min(image.shape[0], region.y + region.h)
        if right <= x or bottom <= y:
            return None

        hsv = cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2HSV)
        white = (
            (hsv[:, :, 1] <= vision_config.DIGIT_WHITE_SATURATION)
            & (hsv[:, :, 2] >= vision_config.DIGIT_WHITE_VALUE)
        ).astype(np.uint8)
        dark = hsv[:, :, 2] < vision_config.DIGIT_OUTLINE_VALUE
        _, components, stats, _ = cv2.connectedComponentsWithStats(white)
        row_height = float(np.median([d.bbox.h for d in digits]))
        row_center = float(np.median([d.bbox.y + d.bbox.h / 2 - y for d in digits]))
        radius = max(1, round(vision_config.DIGIT_OUTLINE_RADIUS * profile.scale))
        kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
        covered = np.zeros(white.shape, np.uint8)
        for digit in digits:
            b = digit.bbox
            cv2.rectangle(covered, (b.x - x, b.y - y), (b.x + b.w - x, b.y + b.h - y), 1, -1)

        for idx, (cx, cy, width, height, area) in enumerate(stats[1:], 1):
            minimum_height = max(
                vision_config.DIGIT_MIN_HEIGHT * profile.scale,
                vision_config.DIGIT_HEIGHT_FRACTION * row_height,
            )
            if height < minimum_height or area < vision_config.DIGIT_MIN_AREA * profile.scale**2:
                continue
            if (
                height > vision_config.DIGIT_MAX_HEIGHT_FRACTION * row_height
                or width > vision_config.DIGIT_MAX_ASPECT * height
                or abs(cy + height / 2 - row_center)
                > vision_config.DIGIT_ROW_CENTER_TOLERANCE * row_height
            ):
                continue
            glyph = components == idx
            local = glyph[
                max(0, cy - radius) : cy + height + radius,
                max(0, cx - radius) : cx + width + radius,
            ].astype(np.uint8)
            ring = (cv2.dilate(local, kernel) > 0) & (local == 0)
            local_dark = dark[
                max(0, cy - radius) : cy + height + radius,
                max(0, cx - radius) : cx + width + radius,
            ]
            if not ring.any() or float(local_dark[ring].mean()) < vision_config.DIGIT_OUTLINE_MIN_COVERAGE:
                continue
            if float(covered[glyph].mean()) < vision_config.DIGIT_COVERAGE:
                return None
        return int("".join(d.label for d in digits))

    def _read_count(
        self, image: np.ndarray, profile: ScreenProfile, count_region: BBox
    ) -> int | None:
        count = self._number(image, profile, count_region, "count_digit")
        if count is None and self.digit_matcher.has_category("loot_digit"):
            count = self._number(image, profile, count_region, "loot_digit")
        return count

    def _has_flexible_digits(self) -> bool:
        labels = {
            t.label
            for t in self.digit_matcher.templates
            if t.category in {"count_digit", "loot_digit"}
        }
        return len(labels) >= vision_config.FLEX_MIN_DIGIT_LABELS

    def _match_buildings(
        self,
        image: np.ndarray,
        profile: ScreenProfile,
        center: tuple[int, int] | None,
    ) -> tuple[Detection | None, list[Detection]]:
        if not self._building_templates:
            self.diagnostics.append(
                "Template bangunan Builder Base belum tersedia; town_hall=None dan defenses kosong."
            )
            return None, []
        if center is None:
            return None, []

        cx, cy = center
        rx, ry = (round(d * profile.scale) for d in vision_config.BUILDING_SEARCH_RADIUS)
        left, top, right, bottom = profile.insets
        _, army_top = profile.to_screen((0, vision_config.ARMY_TOP), Corner.BOTTOM_LEFT)
        x0 = max(left, cx - rx)
        y0 = max(top, cy - ry)
        x1 = min(image.shape[1] - right, cx + rx)
        y1 = min(image.shape[0] - bottom, army_top, cy + ry)
        if x1 <= x0 or y1 <= y0:
            return None, []

        gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        coarse = cv2.resize(gray, None, fx=bb_config.BB_BUILDING_COARSE_SCALE, fy=bb_config.BB_BUILDING_COARSE_SCALE, interpolation=cv2.INTER_AREA)
        masks = hud_rectangles(profile)
        hall_labels = {t.label for t in self._building_templates if t.is_hall}
        candidates: list[Detection] = []
        for tpl in self._building_templates:
            seen_sizes: set[tuple[int, int]] = set()
            for scale in (profile.scale * factor for factor in bb_config.BB_BUILDING_SCALE_FACTORS):
                size = (
                    max(1, round(tpl.gray.shape[1] * scale)),
                    max(1, round(tpl.gray.shape[0] * scale)),
                )
                if size in seen_sizes or size[0] > gray.shape[1] or size[1] > gray.shape[0]:
                    continue
                seen_sizes.add(size)
                patch = cv2.resize(
                    tpl.gray,
                    size,
                    interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
                )
                if float(patch.std()) < 1.0:
                    continue
                coarse_patch = cv2.resize(patch, None, fx=bb_config.BB_BUILDING_COARSE_SCALE,
                                          fy=bb_config.BB_BUILDING_COARSE_SCALE, interpolation=cv2.INTER_AREA)
                scores = cv2.matchTemplate(coarse, coarse_patch, cv2.TM_CCOEFF_NORMED)
                scores = np.nan_to_num(scores, nan=-1.0, posinf=-1.0, neginf=-1.0)
                peaks = (scores >= tpl.threshold - bb_config.BB_BUILDING_COARSE_TOLERANCE) & (scores == cv2.dilate(scores, None))
                ys, xs = np.where(peaks)
                order = np.argsort(scores[ys, xs])[::-1][:bb_config.BB_BUILDING_COARSE_PEAKS]
                for idx in order:
                    px = round(int(xs[idx]) / bb_config.BB_BUILDING_COARSE_SCALE)
                    py = round(int(ys[idx]) / bb_config.BB_BUILDING_COARSE_SCALE)
                    pad = bb_config.BB_BUILDING_REFINE_PAD
                    ax, ay = max(0, px-pad), max(0, py-pad)
                    bx, by = min(gray.shape[1], px+size[0]+pad), min(gray.shape[0], py+size[1]+pad)
                    local = gray[ay:by, ax:bx]
                    if local.shape[0] < size[1] or local.shape[1] < size[0]:
                        continue
                    fine = cv2.matchTemplate(local, patch, cv2.TM_CCOEFF_NORMED)
                    _, confidence, _, location = cv2.minMaxLoc(fine)
                    if confidence < tpl.threshold:
                        continue
                    px, py = ax + location[0], ay + location[1]
                    box = BBox(x0 + px, y0 + py, size[0], size[1])
                    bx, by = box.center
                    if abs(bx - cx) / max(1, rx) + abs(by - cy) / max(1, ry) > vision_config.BUILDING_DIAMOND_MARGIN:
                        continue
                    if any(
                        box.x < mc and box.x + box.w > ma and box.y < md and box.y + box.h > mb
                        for ma, mb, mc, md in masks
                    ):
                        continue
                    candidates.append(
                        Detection(tpl.label, box, float(np.clip(confidence, 0.0, 1.0)))
                    )

        kept = nms(candidates)
        builder_hall = next((d for d in kept if d.label in hall_labels), None)
        defenses = [d for d in kept if d.label not in hall_labels]
        return builder_hall, defenses

    def analyze_base(self, img: Image) -> BaseAnalysis:
        profile = self._profile(img)
        self.diagnostics = []
        self.detections = []

        is_bb_frame = self._is_bb_bar(img, profile) or is_bb_cave(img)
        boundary_fn = (
            analyze_bb_boundary
            if is_bb_frame
            else analyze_boundary
        )
        zoom_ok, hidden_bottom, spawn_points, center = boundary_fn(img, profile)
        if center is None:
            self.diagnostics.append(
                "Batas deploy Builder Base tidak cukup jelas; zoom_ok=False dan spawn point kosong."
            )
        if not is_bb_frame and self.bb_template_dir.resolve() == ui_config.BB_TEMPLATE_DIR.resolve():
            self.diagnostics.append("Template bangunan Builder Base dilewati pada frame non-BB.")
            builder_hall, defenses = None, []
        else:
            builder_hall, defenses = self._match_buildings(img, profile, center)
        self.detections.extend(defenses)
        if builder_hall is not None:
            self.detections.append(builder_hall)

        return BaseAnalysis(
            screen_size=profile.screen_size,
            town_hall=builder_hall,
            zoom_ok=zoom_ok,
            hidden_bottom=hidden_bottom,
            defenses=defenses,
            spawn_points=spawn_points,
            core_center=center,
            loot=Loot(0, 0, 0),
        )

    def detect_army(self, img: Image) -> list[ArmySlot]:
        profile = self._profile(img)
        self.diagnostics = []
        self.detections = []

        if self._is_bb_bar(img, profile):
            return self._detect_bb_army(img, profile)

        bar_ok, bg_v = detect_army_bar(img, profile)
        if not bar_ok:
            return []

        cards = find_filled_cards(img, profile, bg_v)
        if not cards:
            return []

        region = self._army_region(profile)
        count_h = max(1, round(vision_config.ARMY_COUNT_HEIGHT * profile.scale))
        has_digits = self._has_flexible_digits()
        card_feats = [_card_features(img, card) for card in cards]
        card_counts: list[int | None] = [None] * len(cards)

        # Guard HV-vs-BB: Builder Base tidak punya spell maupun Clan Castle.
        for idx, (card, feats) in enumerate(zip(cards, card_feats)):
            count = (
                self._read_count(img, profile, BBox(card.x, region.y, card.w, count_h))
                if has_digits
                else None
            )
            card_counts[idx] = count
            has_count = (count is not None and count > 0) or _has_count_glyph(feats)
            is_hv_spell = (
                has_count
                and feats["hdr_purple"] >= vision_config.FLEX_HDR_COLOR_MIN
                and feats["hdr_purple"] > feats["hdr_blue"]
            )
            is_hv_cc = (not has_count) and _is_clan_castle(feats)
            if is_hv_spell or is_hv_cc:
                self.detections = []
                self.diagnostics.append(
                    "Layar tampak seperti Home Village (kartu spell/CC), bukan Builder Base"
                )
                return []

        card_meta = {id(card): (count, feats) for card, count, feats in zip(cards, card_counts, card_feats)}
        slots: list[ArmySlot] = []
        used: list[BBox] = []

        # Layer 1: optional approved BB unit icon templates (strictly troop/hero only).
        if self.bb_unit_matcher is not None and any(
            self.bb_unit_matcher.has_category(c) for c in _BB_UNIT_CATEGORIES
        ):
            found = self.bb_unit_matcher.find(
                img, profile, set(_BB_UNIT_CATEGORIES), self._army_icon_region(profile)
            )
            for template, detection in found:
                cx, cy = detection.bbox.center
                card = next(
                    (b for b in cards if b.x <= cx < b.x + b.w and b.y <= cy < b.y + b.h),
                    None,
                )
                if card is None:
                    width = max(1, round(vision_config.ARMY_SLOT_WIDTH * profile.scale))
                    height = max(1, round(vision_config.ARMY_SLOT_HEIGHT * profile.scale))
                    card = BBox(cx - width // 2, region.y, width, height)
                if any(
                    overlap(card, prev) > vision_config.NMS_IOU
                    or prev.x <= cx < prev.x + prev.w
                    for prev in used
                ):
                    continue
                used.append(card)
                unit_info = lookup_bb_unit(template.label)
                canonical_name = unit_info.name if unit_info is not None else template.label
                kind = "hero" if template.category == "hero" else "troop"
                if kind == "hero":
                    count: int | None = 1
                elif id(card) in card_meta:
                    count = card_meta[id(card)][0]
                else:
                    count = self._read_count(
                        img, profile, BBox(card.x, region.y, card.w, count_h)
                    )
                if count is None:
                    self.diagnostics.append(
                        f"Jumlah {canonical_name} tidak terbaca; slot tidak ready."
                    )
                b = detection.bbox
                hsv = cv2.cvtColor(img[b.y : b.y + b.h, b.x : b.x + b.w], cv2.COLOR_BGR2HSV)
                colorful = float(np.median(hsv[:, :, 1])) >= vision_config.READY_SATURATION
                ability_ready = detect_ability_ready(img, profile, card) if kind == "hero" else None
                slots.append(
                    ArmySlot(
                        name=canonical_name,
                        kind=kind,
                        count=count or 0,
                        slot_pos=card.center,
                        ready=count is not None and count > 0 and colorful,
                        ability_ready=ability_ready,
                    )
                )
                self.detections.append(
                    Detection(f"{kind}:{canonical_name}", card, detection.confidence)
                )

        # Layer 2: language-free BB generic card discovery (troop vs hero only).
        uncovered = [
            (card, count, feats)
            for card, count, feats in zip(cards, card_counts, card_feats)
            if not overlaps_existing(card, used)
        ]
        if uncovered:
            if not has_digits:
                self.diagnostics.append(
                    "Template digit belum tersedia untuk deteksi bar pasukan Builder Base."
                )
                return sorted(slots, key=lambda s: s.slot_pos[0])

            troop_idx = 0
            hero_idx = 0
            total_heroes = sum(1 for s in slots if s.kind == "hero")
            for card, count, feats in uncovered:
                if count is not None and count > 0:
                    kind = "troop"
                    resolved_count: int | None = count
                elif _has_count_glyph(feats):
                    kind = "troop"
                    resolved_count = None
                elif total_heroes < BB_MAX_HERO_SLOTS:
                    kind = "hero"
                    resolved_count = 1
                    total_heroes += 1
                else:
                    kind = "troop"
                    resolved_count = None

                if kind == "troop":
                    troop_idx += 1
                    name = f"unknown_troop_{troop_idx}"
                else:
                    hero_idx += 1
                    name = f"unknown_hero_{hero_idx}"

                if resolved_count is None:
                    self.diagnostics.append(f"Jumlah {name} tidak terbaca; slot tidak ready.")

                colorful = card_ready(img, profile, card)
                ready = resolved_count is not None and resolved_count > 0 and colorful
                ability_ready = detect_ability_ready(img, profile, card) if kind == "hero" else None
                slots.append(
                    ArmySlot(
                        name=name,
                        kind=kind,
                        count=resolved_count or 0,
                        slot_pos=card.center,
                        ready=ready,
                        ability_ready=ability_ready,
                    )
                )
                self.detections.append(Detection(f"{kind}:{name}", card, 1.0))

        return sorted(slots, key=lambda s: s.slot_pos[0])

    @staticmethod
    def _is_bb_bar(img: np.ndarray, profile: ScreenProfile) -> bool:
        """BB's divider precedes the HV divider; never classify the latter as BB."""
        h, w = img.shape[:2]
        left, _, right, _ = profile.insets
        margin = round((w - left - right) * 0.05)
        x0, x1 = left + margin, w - right - margin
        _, y0 = bottom_center(profile, 0, bb_config.BB_BAR_Y[0])
        _, y1 = bottom_center(profile, 0, bb_config.BB_BAR_Y[1])
        step = max(2, round(3 * profile.scale))
        patch = img[max(0, y0):min(h, y1), x0:x1]
        if patch.shape[0] <= step or patch.shape[1] < 10:
            return False
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        jumps = gray[:-step].mean(axis=1) - gray[step:].mean(axis=1)
        row = int(np.argmax(jumps))
        edge = (gray[row] - gray[row + step] > vision_config.FLEX_BAR_COL_EDGE_DIFF).mean()
        return bool(
            jumps[row] >= bb_config.BB_BAR_MIN_JUMP
            and edge >= bb_config.BB_BAR_MIN_EDGE
            and gray[row].std() <= bb_config.BB_BAR_MAX_STD
        )

    @staticmethod
    def _bb_cards(img: np.ndarray, profile: ScreenProfile) -> list[BBox]:
        """Inspect framed BB camp columns, including gray survivors and the hero shoulder.

        Empty dashed columns retain scenery instead of a bright, filled artwork panel.
        The grid is centered through ScreenProfile, never stretched with aspect ratio.
        """
        cards = []
        columns = [bb_config.BB_CARD_HERO_X] + [
            bb_config.BB_CARD_CAMP_X + i * bb_config.BB_CARD_CAMP_STEP
            for i in range(bb_config.BB_CARD_MAX_CAMPS)
        ]
        for ref_x in columns:
            x, y = bottom_center(profile, ref_x, bb_config.BB_CARD_TOP_BOTTOM[0])
            r, b = bottom_center(
                profile, ref_x + bb_config.BB_CARD_WIDTH, bb_config.BB_CARD_TOP_BOTTOM[1]
            )
            if x < 0 or y < 0 or r > img.shape[1] or b > img.shape[0]:
                continue
            al, at, ar, ab = bb_config.BB_CARD_ART_RECT
            ix, iy = bottom_center(profile, ref_x + al, at)
            ir, ib = bottom_center(profile, ref_x + ar, ab)
            art = cv2.cvtColor(img[iy:ib, ix:ir], cv2.COLOR_BGR2HSV)
            if art[:, :, 2].mean() >= bb_config.BB_CARD_MIN_VALUE:
                cards.append(BBox(x, y, r - x, b - y))
        return cards

    def _detect_bb_army(self, img: np.ndarray, profile: ScreenProfile) -> list[ArmySlot]:
        slots: list[ArmySlot] = []
        indices = {"troop": 0, "hero": 0}
        named_camps: dict[str, int] = {}
        for card in self._bb_cards(img, profile):
            _, top = bottom_center(profile, 0, bb_config.BB_CARD_COUNT_Y[0])
            _, bottom = bottom_center(profile, 0, bb_config.BB_CARD_COUNT_Y[1])
            count_region = BBox(
                card.x + round(card.w * bb_config.BB_CARD_COUNT_LEFT_FRACTION), top,
                max(1, round(card.w * (1 - bb_config.BB_CARD_COUNT_LEFT_FRACTION))), bottom - top,
            )
            count = self._read_count(img, profile, count_region)
            feats = _card_features(img, card)
            badge = img[top:bottom, card.x:card.x + round(card.w * bb_config.BB_CARD_BADGE_WIDTH_FRACTION)]
            hsv = cv2.cvtColor(badge, cv2.COLOR_BGR2HSV)
            sat, val = bb_config.BB_CARD_BADGE_WHITE_HSV
            white = (hsv[:, :, 1] < sat) & (hsv[:, :, 2] > val)
            has_badge = white.mean() > bb_config.BB_CARD_BADGE_MIN_FRACTION
            hero_x, _ = bottom_center(profile, bb_config.BB_CARD_HERO_X, bb_config.BB_CARD_COUNT_Y[0])
            # The hero has no camp header: its purple artwork can reach the top
            # band. Deployed camps can lose their entire badge/header to charge UI.
            is_hero_column = abs(card.x - hero_x) <= profile.scale
            camp = count is not None or has_badge or (
                not is_hero_column and max(feats["hdr_purple"], feats["hdr_blue"])
                >= bb_config.BB_CARD_HEADER_MIN_FRACTION
            )
            kind = "troop" if camp or not is_hero_column else "hero"
            resolved = count if count is not None else 1
            indices[kind] += 1
            name = f"unknown_{kind}_{indices[kind]}"
            confidence = 1.0
            if self.bb_unit_matcher is not None:
                # Exclude camp count/header, level badge and swap button. The
                # artwork crop still contains the grayscale portrait of dead camps.
                _, art_top = bottom_center(profile, 0, _BB_ARTWORK_Y[0])
                _, art_bottom = bottom_center(profile, 0, _BB_ARTWORK_Y[1])
                artwork = BBox(card.x, art_top, card.w, art_bottom - art_top)
                matches = self.bb_unit_matcher.find(img, profile, {kind}, artwork)
                if matches:
                    template, detection = matches[0]
                    info = lookup_bb_unit(template.label)
                    if info is not None and info.kind == kind:
                        named_camps[info.name] = named_camps.get(info.name, 0) + 1
                        occurrence = named_camps[info.name]
                        name = info.name if occurrence == 1 else f"{info.name}_{occurrence}"
                        confidence = detection.confidence
            ready = resolved > 0 and card_ready(img, profile, card)
            ability = detect_ability_ready(img, profile, card) if kind == "hero" else None
            slots.append(ArmySlot(name, kind, resolved, card.center, ready, ability))
            self.detections.append(Detection(f"{kind}:{name}", card, confidence))
        return slots

    def _resolve_stage_detector(self) -> BBScreenStateDetector | None:
        if self.screen_detector is not None:
            return self.screen_detector
        if self._lazy_screen_detector is not None:
            return self._lazy_screen_detector
        ui_dir = self.bb_template_dir / "ui"
        if not (ui_dir / ui_config.BB_STAGE2_BANNER_ICON).is_file():
            return None
        self._lazy_screen_detector = BBScreenStateDetector(
            ui_template_dir=ui_dir, profile=self.profile
        )
        return self._lazy_screen_detector

    def detect_stage(
        self,
        img: Image,
        screen_detector: BBScreenStateDetector | None = None,
    ) -> BBStage:
        """Return `2` when Stage 2 banner is detected on a non-modal frame, else `1`."""
        self._profile(img)
        detector = screen_detector if screen_detector is not None else self._resolve_stage_detector()
        if detector is None or not detector.stage2_available:
            return 1
        obs = detector.classify(img, scouting_army_fn=lambda _: True)
        if obs.state == "bb_stage_2_scouting":
            return 2
        return 1
