"""Extract, cluster and label army icons from real screenshots automatically."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.contracts import ScreenProfile, Corner
from vision import config
from vision.tools.crop_templates import read_image
from vision.tools.llm_vision import VisionClient, write_json


@dataclass
class IconCrop:
    image: np.ndarray
    source: str
    source_size: tuple[int, int]
    roi: tuple[int, int, int, int]
    sharpness: float


def bottom_center(profile: ScreenProfile, x: int, y: int) -> tuple[int, int]:
    """Center anchor assembled from ScreenProfile's calibrated corner mappings."""
    left, sy = profile.to_screen((0, y), Corner.BOTTOM_LEFT)
    right, _ = profile.to_screen((profile.reference_size[0], y), Corner.BOTTOM_RIGHT)
    return round((left + right) / 2 + (x - profile.reference_size[0] / 2) * profile.scale), sy


def fixture_paths(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})


def extract_icons(image: np.ndarray, source: Path, profile: ScreenProfile | None = None) -> list[IconCrop]:
    profile = profile or ScreenProfile((image.shape[1], image.shape[0]))
    if profile.screen_size != (image.shape[1], image.shape[0]):
        raise ValueError("Screenshot and ScreenProfile sizes differ.")
    results = []
    for left in config.AUTO_SLOT_LEFTS:
        hx, hy = bottom_center(profile, left, config.AUTO_HEADER_TOP)
        hr, hb = bottom_center(profile, left + config.AUTO_SLOT_WIDTH, config.AUTO_HEADER_BOTTOM)
        if min(hx, hy) < 0 or hr > image.shape[1] or hb > image.shape[0]:
            continue
        header = cv2.cvtColor(image[hy:hb, hx:hr], cv2.COLOR_BGR2HSV)
        coverage = np.mean(cv2.inRange(header, config.AUTO_HEADER_HSV_LOW, config.AUTO_HEADER_HSV_HIGH) > 0)
        if coverage < config.AUTO_HEADER_MIN_COVERAGE:
            continue
        x, y = bottom_center(profile, left + config.AUTO_ICON_INSET, config.AUTO_ICON_TOP)
        r, b = bottom_center(profile, left + config.AUTO_SLOT_WIDTH - config.AUTO_ICON_INSET, config.AUTO_ICON_BOTTOM)
        if min(x, y) < 0 or r > image.shape[1] or b > image.shape[0] or r <= x or b <= y:
            continue
        crop = image[y:b, x:r].copy()
        size = (round((r - x) / profile.scale), round((b - y) / profile.scale))
        normalized = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
        sharpness = float(cv2.Laplacian(cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        try:
            provenance = source.resolve().relative_to(config.PACKAGE_DIR.parent).as_posix()
        except ValueError:
            provenance = str(source.resolve())
        results.append(IconCrop(normalized, provenance, profile.screen_size, (x, y, r - x, b - y), sharpness))
    return results


def features(image: np.ndarray):
    resized = cv2.resize(image, config.CLUSTER_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return gray, hist


def similarity(a, b) -> tuple[float, float]:
    """SSIM luminance/structure plus color histogram correlation, no dependency."""
    x, hx = a
    y, hy = b
    mx, my = cv2.GaussianBlur(x, (7, 7), 1.5), cv2.GaussianBlur(y, (7, 7), 1.5)
    vx = cv2.GaussianBlur(x*x, (7, 7), 1.5) - mx*mx
    vy = cv2.GaussianBlur(y*y, (7, 7), 1.5) - my*my
    cov = cv2.GaussianBlur(x*y, (7, 7), 1.5) - mx*my
    score = ((2*mx*my + 6.5025) * (2*cov + 58.5225)) / ((mx*mx + my*my + 6.5025) * (vx + vy + 58.5225))
    return float(score.mean()), cv2.compareHist(hx, hy, cv2.HISTCMP_CORREL)


def cluster_icons(crops: list[IconCrop]) -> list[list[IconCrop]]:
    groups: list[list[IconCrop]] = []
    representatives = []
    for crop in sorted(crops, key=lambda c: (-c.sharpness, c.source, c.roi)):
        feature = features(crop.image)
        best, best_score = None, -1.0
        for idx, representative in enumerate(representatives):
            ssim, hist = similarity(feature, representative)
            if ssim >= config.CLUSTER_SSIM_THRESHOLD and hist >= config.CLUSTER_HIST_THRESHOLD and ssim > best_score:
                best, best_score = idx, ssim
        if best is None:
            groups.append([crop])
            representatives.append(feature)
        else:
            groups[best].append(crop)
    return groups


def validate_unit(result: dict) -> tuple[str, str]:
    name, kind = result.get("name", ""), result.get("kind", "")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", name):
        raise ValueError("LLM army name must be English snake_case.")
    if kind not in {"troop", "spell", "hero", "siege", "clan_castle"}:
        raise ValueError("LLM army kind is invalid.")
    return name, kind


def save_png(path: Path, image: np.ndarray, compression: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    params=[] if compression is None else [cv2.IMWRITE_PNG_COMPRESSION,compression]
    ok, encoded = cv2.imencode(".png", image,params)
    if not ok:
        raise OSError("Cannot encode template PNG.")
    path.write_bytes(encoded.tobytes())


def prepare_army(directory: Path, output: Path, client) -> list[dict]:
    paths = fixture_paths(directory)
    if not paths:
        raise ValueError("Tidak ada fixture base asli.")
    crops = []
    for path in paths:
        crops.extend(extract_icons(read_image(path), path))
    groups = cluster_icons(crops)
    records = []
    prompt = ('Identify this Clash of Clans army-bar icon. It is a cropped icon, no count/level. '
              'Return ONLY JSON {"name":"<English snake_case>","kind":"troop|spell|hero|siege|clan_castle"}. '
              'Use canonical names, e.g. pekka, dragon, wall_breaker, barbarian_king, archer_queen, rage, freeze, lightning. '
              'Name the actual unit or spell, not the artwork color.')
    for idx, group in enumerate(groups, 1):
        best = group[0]
        name, kind = validate_unit(client.read_json(best.image, prompt))
        filename = f"army_{idx:03d}_{name}"
        save_png(output / config.ARMY_TEMPLATE_SUBDIR / f"{filename}.png", best.image)
        records.append(dict(name=filename, label=name, category=kind, approved=False, origin="auto_army",
                            path=f"{config.ARMY_TEMPLATE_SUBDIR}/{filename}.png", source=best.source,
                            source_size=list(best.source_size), roi=list(best.roi), examples=len(group)))
        print(f"Army group {idx}/{len(groups)}: {name} ({kind}), {len(group)} crops", flush=True)
    print(f"Extracted {len(crops)} non-empty icons from {len(paths)} screenshots.", flush=True)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=config.FIXTURE_DIR / "bases")
    parser.add_argument("--out", type=Path, default=config.TEMPLATE_DIR)
    args = parser.parse_args(argv)
    from vision.tools.review_labels import replace_records
    records = prepare_army(args.fixtures, args.out, VisionClient())
    replace_records(args.out, records, {"auto_army"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
