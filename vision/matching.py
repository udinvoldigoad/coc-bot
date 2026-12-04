"""Multi-scale icon matching; all public detections use the shared contracts."""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.contracts import BBox, Detection, ScreenProfile
from vision import config
from vision.tools.crop_templates import read_image


@dataclass(frozen=True)
class Template:
    name: str
    label: str
    category: str
    gray: np.ndarray
    threshold: float


def overlap(a: BBox, b: BBox) -> float:
    width = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    height = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    intersection = width * height
    return intersection / (a.w * a.h + b.w * b.h - intersection)


def nms(detections: list[Detection], threshold: float = config.NMS_IOU) -> list[Detection]:
    """Class-agnostic suppression also removes competing labels/level variants."""
    kept: list[Detection] = []
    for candidate in sorted(detections, key=lambda d: d.confidence, reverse=True):
        if all(overlap(candidate.bbox, other.bbox) <= threshold for other in kept):
            kept.append(candidate)
    return kept


class TemplateMatcher:
    def __init__(self, directory: Path = config.TEMPLATE_DIR):
        self.templates: list[Template] = []
        self.rejected: list[str] = []
        manifest_path = Path(directory) / config.MANIFEST_NAME
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"templates": []}
        labels_path = Path(directory) / config.LABELS_NAME
        catalog = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else {"approved": False, "templates": []}
        indexed = {r["path"]: r for r in catalog["templates"]}
        records = []
        seen = set()
        for legacy in manifest["templates"]:
            record = indexed.get(legacy["path"], legacy)
            seen.add(record["path"])
            # Existing direct manual crops remain trusted. An explicit false
            # always wins; generated subdirectories require catalog approval.
            automatic = record.get("origin", "").startswith("auto_") or Path(record["path"]).parent != Path(".")
            if record.get("approved", not automatic) is not True or (automatic and catalog.get("approved") is not True):
                self.rejected.append(record["path"])
                continue
            records.append(record)
        for record in catalog["templates"]:
            if record["path"] in seen:
                continue
            if record.get("approved") is not True or catalog.get("approved") is not True:
                self.rejected.append(record["path"])
                continue
            records.append(record)
        for record in records:
            # Buildings have their own signed approval checks in BuildingMatcher.
            if record.get("origin") == "auto_buildings":
                continue
            category = record["category"]
            if category not in config.CATEGORIES:
                raise ValueError(f"Kategori template tidak dikenal: {category}")
            path = (Path(directory) / record["path"]).resolve()
            if not path.is_relative_to(Path(directory).resolve()):
                raise ValueError("Path template keluar dari direktori templates.")
            automatic = record.get("origin", "").startswith("auto_")
            if automatic and (not record.get("sha256") or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]):
                self.rejected.append(record["path"])
                continue
            gray = cv2.cvtColor(read_image(path), cv2.COLOR_BGR2GRAY)
            if gray.std() < 1:
                raise ValueError(f"Template tanpa detail tidak bisa dicocokkan: {path}")
            label = record["label"]
            if category.endswith("digit") and (len(label) != 1 or label not in "0123456789"):
                raise ValueError(f"Label digit tidak valid: {label!r}")
            threshold = float(record.get("threshold", config.DIGIT_THRESHOLD if category.endswith("digit") else config.MATCH_THRESHOLD))
            if not 0 < threshold <= 1:
                raise ValueError(f"Threshold tidak valid: {threshold}")
            self.templates.append(Template(record["name"], label, category, gray, threshold))

    def has_category(self, category: str) -> bool:
        return any(t.category == category for t in self.templates)

    def find(self, image: np.ndarray, profile: ScreenProfile, categories: set[str],
             region: BBox | None = None) -> list[tuple[Template, Detection]]:
        region = region or BBox(0, 0, image.shape[1], image.shape[0])
        x, y = max(0, region.x), max(0, region.y)
        right = min(image.shape[1], region.x + region.w)
        bottom = min(image.shape[0], region.y + region.h)
        if right <= x or bottom <= y:
            return []
        gray = cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2GRAY)
        candidates: list[tuple[Template, Detection]] = []
        for template in self.templates:
            if template.category not in categories:
                continue
            sizes: set[tuple[int, int]] = set()
            for scale in profile.template_scales():
                th, tw = template.gray.shape
                size = (max(1, round(tw * scale)), max(1, round(th * scale)))
                if size in sizes or size[0] > gray.shape[1] or size[1] > gray.shape[0]:
                    continue
                sizes.add(size)
                patch = cv2.resize(template.gray, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
                if patch.std() < 1:
                    continue
                scores = cv2.matchTemplate(gray, patch, cv2.TM_CCOEFF_NORMED)
                scores = np.nan_to_num(scores, nan=-1, posinf=-1, neginf=-1)
                peaks = (scores >= template.threshold) & (scores == cv2.dilate(scores, None))
                ys, xs = np.where(peaks)
                order = np.argsort(scores[ys, xs])[::-1][:config.MAX_MATCHES_PER_TEMPLATE]
                for idx in order:
                    px, py = int(xs[idx]), int(ys[idx])
                    detection = Detection(template.label, BBox(x + px, y + py, *size), float(np.clip(scores[py, px], 0, 1)))
                    candidates.append((template, detection))
        kept: list[tuple[Template, Detection]] = []
        for template, detection in sorted(candidates, key=lambda pair: pair[1].confidence, reverse=True):
            if all(overlap(detection.bbox, d.bbox) <= config.NMS_IOU for _, d in kept):
                kept.append((template, detection))
        return kept
