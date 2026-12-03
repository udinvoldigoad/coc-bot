"""Write annotated real screenshots and a JSON report without opening a GUI."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import cv2

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vision import config
from vision.detector import Vision
from vision.tools.crop_templates import read_image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="File screenshot atau folder fixture asli.")
    parser.add_argument("--templates", type=Path, default=config.TEMPLATE_DIR)
    parser.add_argument("--out", type=Path, default=config.DEBUG_DIR)
    args = parser.parse_args(argv)
    files = sorted(p for p in args.fixture.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}) if args.fixture.is_dir() else [args.fixture]
    if not files:
        parser.error("Tidak ada screenshot asli di folder input.")
    try:
        vision = Vision(args.templates)
        args.out.mkdir(parents=True, exist_ok=True)
        for source in files:
            image = read_image(source)
            base = vision.analyze_base(image)
            detections = list(vision.detections)
            diagnostics = list(vision.diagnostics)
            army = vision.detect_army(image)
            detections.extend(vision.detections)
            diagnostics.extend(vision.diagnostics)
            overlay = image.copy()
            for d in detections:
                b = d.bbox
                cv2.rectangle(overlay, (b.x, b.y), (b.x + b.w, b.y + b.h), config.OVERLAY_COLOR, 2)
                cv2.putText(overlay, f"{d.label} {d.confidence:.2f}", (b.x, max(18, b.y - 4)), cv2.FONT_HERSHEY_SIMPLEX, .55, config.OVERLAY_COLOR, 2)
            for sp in base.spawn_points:
                cv2.circle(overlay, sp.pos, 6, config.OVERLAY_SPAWN_COLOR, -1)
                cv2.putText(overlay, f"{sp.id}:{sp.side.value}", sp.pos, cv2.FONT_HERSHEY_SIMPLEX, .45, config.OVERLAY_SPAWN_COLOR, 1)
            status = f"zoom_ok={base.zoom_ok} hidden_bottom={base.hidden_bottom} loot={base.loot.gold}/{base.loot.elixir}/{base.loot.dark_elixir}"
            cv2.rectangle(overlay, (0, 0), (min(image.shape[1], 1300), 65), (0, 0, 0), -1)
            cv2.putText(overlay, status, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, config.OVERLAY_COLOR, 2)
            cv2.putText(overlay, f"diagnostics={len(diagnostics)}; see JSON; army slots={len(army)}", (12, 52), cv2.FONT_HERSHEY_SIMPLEX, .60, config.OVERLAY_COLOR, 1)
            target = args.out / f"{source.stem}_overlay.png"
            ok, encoded = cv2.imencode(".png", overlay)
            if not ok:
                raise OSError(f"Gagal encode overlay: {target}")
            target.write_bytes(encoded.tobytes())
            report = dict(source=str(source), base=asdict(base), army=[asdict(slot) for slot in army],
                          excluded_templates=vision.matcher.rejected,
                          detections=[asdict(d) for d in detections], diagnostics=diagnostics)
            target.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"{target}: {status}; army={len(army)}; diagnostics={len(diagnostics)}")
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        print(f"Gagal: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
