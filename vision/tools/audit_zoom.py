"""Audit both real zoom classes through the production Vision.analyze_base."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vision import Vision, config
from vision.tools.auto_army import fixture_paths
from vision.tools.crop_templates import read_image
from vision.tools.llm_vision import write_json


def audit(directory: Path, expected_zoom_ok: bool = True) -> dict:
    paths = fixture_paths(directory)
    if not paths:
        raise ValueError("Tidak ada screenshot asli untuk audit zoom.")
    rows = []
    vision = Vision()
    for path in paths:
        image = read_image(path)
        base = vision.analyze_base(image)
        rows.append(dict(file=path.name, zoom_ok=base.zoom_ok, hidden_bottom=base.hidden_bottom,
                         spawn_count=len(base.spawn_points)))
    failures = [row["file"] for row in rows if row["zoom_ok"] != expected_zoom_ok]
    return dict(total=len(rows), expected_zoom_ok=expected_zoom_ok, errors=len(failures),
                error_files=failures, rows=rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=config.FIXTURE_DIR / "bases")
    parser.add_argument("--zoomed-fixtures", type=Path, default=config.FIXTURE_DIR / "bases_zoomed")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", type=Path, default=config.DEBUG_DIR / "zoom_after.json")
    args = parser.parse_args(argv)
    after = audit(args.fixtures)
    zoomed = audit(args.zoomed_fixtures, expected_zoom_ok=False)
    report = dict(after=after, zoomed=zoomed, calibration=dict(
        top_extrapolation_allowance=config.ZOOM_TOP_EXTRAPOLATION_ALLOWANCE,
        side_clearance=config.ZOOM_SIDE_CLEARANCE,
        camera_magnifications=list(config.ZOOM_CAMERA_MAGNIFICATIONS),
        landmarks=[dict(file=p.name, threshold=t) for p, t in config.ZOOM_LANDMARKS],
        zoomed_validation="real_fixtures",
    ))
    if args.baseline:
        before = json.loads(args.baseline.read_text(encoding="utf-8"))
        report["before"] = {key: before[key] for key in ("total", "false_negatives", "false_negative_files")}
        print(f"Before: {report['before']['false_negatives']}/{report['before']['total']}")
        for filename in report["before"]["false_negative_files"]:
            print(f"  {filename}")
    write_json(args.out, report)
    for directory, result in ((args.fixtures, after), (args.zoomed_fixtures, zoomed)):
        print(f"{directory.name}: {result['errors']}/{result['total']} errors")
        for row in result["rows"]:
            print(f"{directory.name}/{row['file']}\t{row['zoom_ok']}")
    print(f"Report: {args.out}")
    return int(bool(after["errors"] or zoomed["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
