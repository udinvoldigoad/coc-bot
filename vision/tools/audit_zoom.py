"""Measure maximum-zoom false negatives using the production boundary routine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.contracts import ScreenProfile
from vision import config
from vision.boundary import analyze_boundary
from vision.tools.auto_army import fixture_paths
from vision.tools.crop_templates import read_image
from vision.tools.llm_vision import write_json


def audit(directory: Path) -> dict:
    paths = fixture_paths(directory)
    if not paths:
        raise ValueError("Tidak ada screenshot asli untuk audit zoom.")
    rows = []
    for path in paths:
        image = read_image(path)
        profile = ScreenProfile((image.shape[1], image.shape[0]))
        zoom_ok, hidden_bottom, spawns, _ = analyze_boundary(image, profile)
        rows.append(dict(file=path.name, zoom_ok=zoom_ok, hidden_bottom=hidden_bottom,
                         spawn_count=len(spawns)))
    failures = [row["file"] for row in rows if not row["zoom_ok"]]
    return dict(total=len(rows), false_negatives=len(failures),
                false_negative_files=failures, rows=rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=config.FIXTURE_DIR / "bases")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", type=Path, default=config.DEBUG_DIR / "zoom_after.json")
    args = parser.parse_args(argv)
    after = audit(args.fixtures)
    report = dict(after=after, calibration=dict(
        top_extrapolation_allowance=config.ZOOM_TOP_EXTRAPOLATION_ALLOWANCE,
        side_clearance=config.ZOOM_SIDE_CLEARANCE,
        reference_size=list(ScreenProfile((2400, 1080)).reference_size),
        zoomed_validation="pending_real_fixtures",
    ))
    if args.baseline:
        before = json.loads(args.baseline.read_text(encoding="utf-8"))
        report["before"] = {key: before[key] for key in ("total", "false_negatives", "false_negative_files")}
        print(f"Before: {report['before']['false_negatives']}/{report['before']['total']}")
        for filename in report["before"]["false_negative_files"]:
            print(f"  {filename}")
    write_json(args.out, report)
    print(f"After: {after['false_negatives']}/{after['total']}")
    for filename in after["false_negative_files"]:
        print(f"  {filename}")
    print(f"Report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
