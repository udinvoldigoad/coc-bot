"""Offline loot readability audit and real-fixture contact sheets (no OCR)."""

import argparse
import json
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from core.contracts import Corner
from vision import Vision, config
from vision.tools.crop_templates import read_image


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--rounds", type=int, default=config.LOOT_AUDIT_ROUNDS)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    output = config.LOOT_AUDIT_DIR
    output.mkdir(parents=True, exist_ok=True)
    vision = Vision()
    records = []
    panels = []
    images = []
    for path in sorted((config.FIXTURE_DIR / "bases").glob("*.png")):
        image = read_image(path)
        profile = vision._profile(image)
        values = {name: vision._number(image, profile, vision._region(profile, bounds, Corner.TOP_LEFT), "loot_digit")
                  for name, bounds in config.LOOT_REGIONS.items()}
        records.append({"fixture": path.name, **values})
        region = vision._region(profile, config.LOOT_AUDIT_PANEL, Corner.TOP_LEFT)
        panel = image[region.y:region.y + region.h, region.x:region.x + region.w]
        # Normalize real crops only for the contact sheet, never for detection.
        panel = cv2.resize(panel, (325, 185), interpolation=cv2.INTER_AREA)
        panel = cv2.copyMakeBorder(panel, 0, 70, 0, 175, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        cv2.putText(panel, path.stem, (5, 205), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        for index, (name, value) in enumerate(values.items()):
            cv2.putText(panel, f"{name}: {value}", (330, 30 + 50 * index), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
        panels.append(panel)
        images.append(image)
    # Warm caches, then use the same five fixtures in each round for both tags.
    sample = [images[index] for index in (0, 4, 5, 9, 51)]
    vision.analyze_base(sample[0])
    timings = []
    for _ in range(args.rounds):
        for image in sample:
            start = perf_counter()
            vision.analyze_base(image)
            timings.append(perf_counter() - start)
    report = {"tag": args.tag, "records": records, "readable": {
        name: sum(record[name] is not None for record in records) for name in config.LOOT_REGIONS},
        "timings_seconds": timings, "median_seconds": median(timings), "rounds": args.rounds}
    (output / f"{args.tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for start in range(0, len(panels), 12):
        page = panels[start:start + 12]
        page += [np.zeros_like(panels[0])] * (12 - len(page))
        sheet = np.vstack([np.hstack(page[row:row + 3]) for row in range(0, 12, 3)])
        cv2.imwrite(str(output / f"{args.tag}_{start // 12 + 1:02d}.png"), sheet)
    print(json.dumps({key: value for key, value in report.items() if key not in ("records", "timings_seconds")}, indent=2))


if __name__ == "__main__":
    main()
