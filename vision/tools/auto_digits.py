"""Read real loot strips with vision LLM and map connected components to digits."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.contracts import Corner, ScreenProfile
from vision import config
from vision.tools.auto_army import bottom_center, fixture_paths, save_png
from vision.tools.crop_templates import read_image
from vision.tools.llm_vision import VisionClient


def segment_digits(strip: np.ndarray, profile: ScreenProfile, *, count: bool = False) -> list[tuple[int, int, int, int]]:
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, config.DIGIT_WHITE_VALUE), (179, config.DIGIT_WHITE_SATURATION, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = [(int(x), int(y), int(w), int(h)) for x, y, w, h, area in stats[1:]
                  if h >= config.DIGIT_EXTRACTION_MIN_HEIGHT * profile.scale
                  and area >= config.DIGIT_MIN_AREA * profile.scale**2 and w / h <= config.DIGIT_MAX_ASPECT]
    if count and candidates:
        tallest = max(box[3] for box in candidates)
        candidates = [box for box in candidates if box[3] >= config.COUNT_DIGIT_HEIGHT_FRACTION * tallest]
    pad = max(1, round(config.DIGIT_PADDING * profile.scale))
    result = []
    for x, y, w, h in sorted(candidates):
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(strip.shape[1], x + w + pad), min(strip.shape[0], y + h + pad)
        result.append((x1, y1, x2 - x1, y2 - y1))
    return result


def numeric_text(value) -> str:
    # Accept separators but do not coerce arbitrary text/negative values.
    text = str(value)
    if not re.fullmatch(r"[0-9][0-9 ,.]*", text):
        raise ValueError("LLM did not return an unsigned digit string.")
    return re.sub(r"[^0-9]", "", text)


def prepare_digits(directory: Path, output: Path, client) -> list[dict]:
    paths = fixture_paths(directory)
    if not paths:
        raise ValueError("Tidak ada screenshot loot asli.")
    best: dict[tuple[str, str], tuple[float, np.ndarray, dict]] = {}

    def collect(image, source, profile, strip, origin, offset, text, boxes):
        if len(boxes) != len(text):
            print(f"Digit segmentation mismatch in {source.name} {origin}: skipping row.", flush=True)
            return
        ox, oy = offset
        for label, (x, y, w, h) in zip(text, boxes):
            crop = strip[y:y+h, x:x+w]
            normalized = cv2.resize(crop, (max(1, round(w/profile.scale)), max(1, round(h/profile.scale))), interpolation=cv2.INTER_AREA)
            score = float(cv2.Laplacian(cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            category = "count_digit" if origin == "count" else "loot_digit"
            key = category, label
            if key in best and best[key][0] >= score:
                continue
            try:
                provenance = source.resolve().relative_to(config.PACKAGE_DIR.parent).as_posix()
            except ValueError:
                provenance = str(source.resolve())
            record = dict(label=label, category=category, approved=False, origin="auto_digits",
                          source=provenance, source_size=list(profile.screen_size),
                          roi=[ox+x, oy+y, w, h], resource=origin)
            best[key] = score, normalized, record

    for source in paths:
        image = read_image(source)
        profile = ScreenProfile((image.shape[1], image.shape[0]))
        if {digit for category, digit in best if category == "loot_digit"} != set("0123456789"):
            for resource, bounds in config.LOOT_REGIONS.items():
                x, y = profile.to_screen(bounds[:2], Corner.TOP_LEFT)
                r, b = profile.to_screen(bounds[2:], Corner.TOP_LEFT)
                strip = image[max(0,y):min(image.shape[0],b), max(0,x):min(image.shape[1],r)]
                if not strip.size:
                    continue
                boxes = segment_digits(strip, profile)
                if not boxes:
                    continue
                answer = client.read_json(strip, 'Read ONLY the integer resource amount shown in this image. '
                                          'Return JSON {"value":"digits_without_spaces"}. Do not infer missing digits.')
                text = numeric_text(answer.get("value", ""))
                collect(image, source, profile, strip, resource, (x,y), text, boxes)
        # Quantity digits have different UI backgrounds: collect their genuine
        # crops separately and show both fonts in the same review cell.
        if source == paths[0]:
            for left in config.AUTO_SLOT_LEFTS:
                x,y = bottom_center(profile, left, config.AUTO_HEADER_TOP)
                r,b = bottom_center(profile, left+config.AUTO_SLOT_WIDTH, config.AUTO_HEADER_BOTTOM+3)
                if min(x,y) < 0 or r > image.shape[1] or b > image.shape[0]:
                    continue
                strip = image[y:b,x:r]
                boxes = segment_digits(strip, profile, count=True)
                if not boxes:
                    continue
                answer = client.read_json(strip, 'This is an army slot quantity header. Read the quantity after x, '
                                          'ignoring the x. Return ONLY JSON {"value":"digits"}. '
                                          'If no quantity is visible return {"value":null}.')
                if answer.get("value") is None:
                    continue
                text = numeric_text(answer["value"])
                collect(image, source, profile, strip, "count", (x,y), text, boxes)
        completed = {d for cat,d in best if cat=="loot_digit"}
        print(f"Digits after {source.name}: {''.join(sorted(completed))}", flush=True)
        if completed == set("0123456789"):
            break
    missing = set("0123456789") - {d for cat,d in best if cat=="loot_digit"}
    if missing:
        raise ValueError("Belum lengkap digit loot asli: " + "".join(sorted(missing)))
    records = []
    for (category,label), (_,crop,record) in sorted(best.items()):
        name = f"{category}_{label}"
        path = f"{config.DIGIT_TEMPLATE_SUBDIR}/{name}.png"
        save_png(output / path, crop)
        record.update(name=name, path=path)
        records.append(record)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=config.FIXTURE_DIR / "bases")
    parser.add_argument("--out", type=Path, default=config.TEMPLATE_DIR)
    args = parser.parse_args(argv)
    from vision.tools.review_labels import replace_records
    replace_records(args.out, prepare_digits(args.fixtures, args.out, VisionClient()), {"auto_digits"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
