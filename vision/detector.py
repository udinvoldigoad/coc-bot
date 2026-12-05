"""OpenCV implementation of core.contracts.Vision.

Layer 1 matches approved icon templates; Layer 2 discovers uncovered filled army
cards in a language-free way when digit templates are available. Unreadable
counts yield count=0, ready=False.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.contracts import ArmySlot, BaseAnalysis, BBox, Corner, Detection, Loot, ScreenProfile
from vision import config
from vision.army_generic import artwork_ready, detect_generic_slots
from vision.boundary import analyze_boundary
from vision.buildings import BuildingMatcher
from vision.matching import TemplateMatcher, nms, overlap
from vision.tools.auto_army import bottom_center


class Vision:
    def __init__(self, template_dir: Path = config.TEMPLATE_DIR, profile: ScreenProfile | None = None):
        self.matcher = TemplateMatcher(template_dir)
        self.buildings = BuildingMatcher(template_dir)
        self.profile = profile
        self.diagnostics: list[str] = []
        self.detections: list[Detection] = []

    def _profile(self, image: np.ndarray) -> ScreenProfile:
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError("Vision membutuhkan gambar BGR uint8 HxWx3, bukan frame kosong.")
        size = (image.shape[1], image.shape[0])
        if self.profile is not None and self.profile.screen_size != size:
            raise ValueError("Ukuran screenshot berbeda dari ScreenProfile device.")
        return self.profile or ScreenProfile(size)

    @staticmethod
    def _region(profile: ScreenProfile, bounds: tuple[int, int, int, int], corner: Corner) -> BBox:
        x, y = profile.to_screen(bounds[:2], corner)
        right, bottom = profile.to_screen(bounds[2:], corner)
        return BBox(x, y, max(1, right - x), max(1, bottom - y))

    @staticmethod
    def _army_region(profile: ScreenProfile) -> BBox:
        left, top = bottom_center(profile, config.ARMY_LEFT, config.ARMY_TOP)
        right, bottom = bottom_center(profile, profile.reference_size[0] - config.ARMY_RIGHT_MARGIN, config.ARMY_BOTTOM)
        return BBox(left, top, max(1, right - left), max(1, bottom - top))

    @staticmethod
    def _army_icon_region(profile: ScreenProfile) -> BBox:
        left, top = bottom_center(profile, config.ARMY_LEFT, config.ARMY_ICON_SEARCH_TOP)
        right, bottom = bottom_center(
            profile, profile.reference_size[0] - config.ARMY_RIGHT_MARGIN, config.ARMY_ICON_SEARCH_BOTTOM
        )
        return BBox(left, top, max(1, right - left), max(1, bottom - top))

    def _number(self, image: np.ndarray, profile: ScreenProfile, region: BBox, category: str) -> int | None:
        if not self.matcher.has_category(category):
            return None
        found = self.matcher.find(image, profile, {category}, region)
        digits = sorted((d for _, d in found), key=lambda d: d.bbox.x)
        self.detections.extend(digits)
        if not digits:
            return None
        # Crops include padding/outline, so adjacent boxes can overlap slightly.
        # Still reject competing matches that occupy the same glyph.
        if any(a.bbox.x + a.bbox.w > b.bbox.x + config.DIGIT_MAX_OVERLAP * profile.scale
               for a, b in zip(digits, digits[1:])):
            return None
        x, y = max(0, region.x), max(0, region.y)
        right, bottom = min(image.shape[1], region.x + region.w), min(image.shape[0], region.y + region.h)
        if right <= x or bottom <= y:
            return None
        hsv = cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2HSV)
        white = ((hsv[:, :, 1] <= config.DIGIT_WHITE_SATURATION) & (hsv[:, :, 2] >= config.DIGIT_WHITE_VALUE)).astype(np.uint8)
        dark = hsv[:, :, 2] < config.DIGIT_OUTLINE_VALUE
        _, components, stats, _ = cv2.connectedComponentsWithStats(white)
        row_height = float(np.median([d.bbox.h for d in digits]))
        row_center = float(np.median([d.bbox.y + d.bbox.h / 2 - y for d in digits]))
        radius = max(1, round(config.DIGIT_OUTLINE_RADIUS * profile.scale))
        # INTER_AREA mixes a thin black outline with the neighboring artwork.
        # At reduced resolution fewer ring pixels remain below the dark cutoff;
        # keep those real, unmatched glyphs in the completeness check. Native
        # resolution retains the stricter scenery/snow rejection threshold.
        outline_coverage = config.DIGIT_OUTLINE_MIN_COVERAGE * min(1.0, profile.scale)
        kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
        covered = np.zeros(white.shape, np.uint8)
        for digit in digits:
            b = digit.bbox
            cv2.rectangle(covered, (b.x - x, b.y - y), (b.x + b.w - x, b.y + b.h - y), 1, -1)
        for idx, (cx, cy, width, height, area) in enumerate(stats[1:], 1):
            minimum_height = max(config.DIGIT_MIN_HEIGHT * profile.scale,
                                 config.DIGIT_HEIGHT_FRACTION * row_height)
            if height < minimum_height or area < config.DIGIT_MIN_AREA * profile.scale**2:
                continue
            # Snow/scenery is white too. A glyph must follow the matched row's
            # geometry and have the game's dark outline. Use the entire row,
            # not just the span of matches: a missing first/last digit must fail.
            if (height > config.DIGIT_MAX_HEIGHT_FRACTION * row_height
                or width > config.DIGIT_MAX_ASPECT * height
                or abs(cy + height / 2 - row_center) > config.DIGIT_ROW_CENTER_TOLERANCE * row_height):
                continue
            glyph = components == idx
            local = glyph[max(0, cy - radius):cy + height + radius,
                          max(0, cx - radius):cx + width + radius].astype(np.uint8)
            ring = (cv2.dilate(local, kernel) > 0) & (local == 0)
            local_dark = dark[max(0, cy - radius):cy + height + radius,
                              max(0, cx - radius):cx + width + radius]
            if not ring.any() or float(local_dark[ring].mean()) < outline_coverage:
                continue
            if float(covered[glyph].mean()) < config.DIGIT_COVERAGE:
                return None
        return int("".join(d.label for d in digits))

    def _read_count(self, image: np.ndarray, profile: ScreenProfile, count_region: BBox) -> int | None:
        count = self._number(image, profile, count_region, "count_digit")
        if count is None and self.matcher.has_category("loot_digit"):
            count = self._number(image, profile, count_region, "loot_digit")
        return count

    def _has_flexible_digits(self) -> bool:
        labels = {t.label for t in self.matcher.templates if t.category in {"count_digit", "loot_digit"}}
        return len(labels) >= config.FLEX_MIN_DIGIT_LABELS

    def _cards(self, image: np.ndarray, profile: ScreenProfile, region: BBox) -> list[BBox]:
        x, y = max(0, region.x), max(0, region.y)
        view = image[y:min(image.shape[0], region.y + region.h), x:min(image.shape[1], region.x + region.w)]
        if not view.size:
            return []
        edges = cv2.Canny(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY), *config.CARD_CANNY)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            cx, cy, w, h = cv2.boundingRect(contour)
            if (config.CARD_WIDTH_RANGE[0] * config.ARMY_SLOT_WIDTH * profile.scale <= w <= config.CARD_WIDTH_RANGE[1] * config.ARMY_SLOT_WIDTH * profile.scale
                and config.CARD_HEIGHT_RANGE[0] * config.ARMY_SLOT_HEIGHT * profile.scale <= h <= config.CARD_HEIGHT_RANGE[1] * config.ARMY_SLOT_HEIGHT * profile.scale):
                candidates.append(Detection("slot", BBox(x + cx, y + cy, w, h), min(1.0, w * h / (config.ARMY_SLOT_WIDTH * config.ARMY_SLOT_HEIGHT * profile.scale**2))))
        return [d.bbox for d in nms(candidates)]

    def detect_army(self, img: np.ndarray) -> list[ArmySlot]:
        profile = self._profile(img)
        self.diagnostics = []
        self.detections = []
        categories = {"troop", "spell", "hero", "siege", "clan_castle"}
        if not any(self.matcher.has_category(c) for c in categories):
            self.diagnostics.append("Template army belum tersedia/disetujui; jalankan auto_prepare dan review labels_review.png.")
            return []
        region = self._army_region(profile)
        cards = self._cards(img, profile, region)
        found = self.matcher.find(img, profile, categories, self._army_icon_region(profile))
        slots: list[ArmySlot] = []
        used: list[BBox] = []
        for template, detection in found:
            cx, cy = detection.bbox.center
            card = next((b for b in cards if b.x <= cx < b.x + b.w and b.y <= cy < b.y + b.h), None)
            if card is None:
                # Art/crowns can break the Canny outline despite a strong icon
                # match. Recover the column from that icon, anchored to the bar.
                width = max(1, round(config.ARMY_SLOT_WIDTH * profile.scale))
                height = max(1, round(config.ARMY_SLOT_HEIGHT * profile.scale))
                card = BBox(cx - width // 2, region.y, width, height)
            if any(overlap(card, previous) > config.NMS_IOU or
                   previous.x <= cx < previous.x + previous.w for previous in used):
                continue
            used.append(card)
            # Header height is anchored to the bar, independent of cropped icon
            # or a partial card contour (common for hero crowns and spell art).
            count_region = BBox(card.x, region.y, card.w, max(1, round(config.ARMY_COUNT_HEIGHT * profile.scale)))
            if template.category in {"hero", "clan_castle"}:
                count: int | None = 1
            else:
                count = self._read_count(img, profile, count_region)
            if count is None:
                self.diagnostics.append(f"Jumlah {template.label} tidak terbaca; slot tidak ready.")
            b = detection.bbox
            colorful = artwork_ready(img[b.y:b.y + b.h, b.x:b.x + b.w])
            slots.append(ArmySlot(template.label, template.category, count or 0, card.center,
                                  ready=count is not None and count > 0 and colorful,
                                  ability_ready=None))
            self.detections.append(Detection(f"{template.category}:{template.label}", card, detection.confidence))
        if self._has_flexible_digits():
            slots.extend(
                detect_generic_slots(
                    img, profile, region, used, slots,
                    self._read_count, self.diagnostics, self.detections,
                )
            )
        return sorted(slots, key=lambda s: s.slot_pos[0])

    def analyze_base(self, img: np.ndarray) -> BaseAnalysis:
        profile = self._profile(img)
        self.diagnostics = []
        self.detections = []
        loot_values = {}
        for name, bounds in config.LOOT_REGIONS.items():
            value = self._number(img, profile, self._region(profile, bounds, Corner.TOP_LEFT), "loot_digit")
            if value is None:
                self.diagnostics.append(f"Loot {name} tidak terbaca; nilai kontrak 0 berarti belum diketahui.")
            loot_values[name] = value or 0
        zoom_ok, hidden_bottom, spawn_points, center = analyze_boundary(img, profile)
        town_hall, defenses = self.buildings.find(img, profile, center)
        self.detections.extend(defenses)
        if town_hall is not None:
            self.detections.append(town_hall)
        if center is None:
            self.diagnostics.append("Batas deploy tidak cukup jelas; zoom_ok=False dan spawn point kosong.")
        if self.matcher.rejected:
            self.diagnostics.append(f"{len(self.matcher.rejected)} template belum disetujui/berubah; tidak digunakan produksi.")
        return BaseAnalysis(profile.screen_size, town_hall, zoom_ok, hidden_bottom,
                            defenses=defenses, spawn_points=spawn_points, core_center=center,
                            loot=Loot(**loot_values))
