"""Safe offline CLI & helper to crop and verify Builder Base UI templates.

Zero ADB / device access: operates strictly on real screenshot files already
saved on disk, normalizes crops to `REFERENCE_SIZE` (2400x1080) via
`ScreenProfile`, and reports dimensions, SHA-256, and multi-scale self-match.

Usage examples (from repo root):
    python -m builder_base.calibrate crop tests/fixtures/bb/bb_result.png \\
        --rect 947 588 82 67 --name bb_result_return_icon.png
    python -m builder_base.calibrate verify tests/fixtures/bb/bb_result.png
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.contracts import REFERENCE_SIZE, ScreenProfile
from vision.tools.crop_templates import read_image

from builder_base import ui_config
from builder_base.screen_state import BBScreenStateDetector
from builder_base.vision import BBVision


@dataclass(frozen=True)
class CropResult:
    output_path: Path
    source_size: tuple[int, int]
    rect: tuple[int, int, int, int]
    template_size: tuple[int, int]
    sha256: str
    self_match_score: float

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["output_path"] = str(self.output_path)
        return data


def _resolve_output_path(output_name: str | Path, output_dir: Path) -> Path:
    if isinstance(output_name, Path):
        target = output_name if output_name.parent != Path(".") else Path(output_dir) / output_name
    else:
        raw = output_name.strip()
        if not raw:
            raise ValueError("output_name tidak boleh kosong.")
        if "/" in raw or "\\" in raw:
            target = Path(raw)
        else:
            target = Path(output_dir) / raw
    if target.suffix.lower() != ".png":
        target = target.with_suffix(".png")
    return target


def _self_match_score(
    source_img: np.ndarray,
    rect: tuple[int, int, int, int],
    template_img: np.ndarray,
    profile: ScreenProfile,
) -> float:
    x, y, w, h = rect
    ih, iw = source_img.shape[:2]
    pad_x = max(16, w // 2)
    pad_y = max(16, h // 2)
    rx0 = max(0, x - pad_x)
    ry0 = max(0, y - pad_y)
    rx1 = min(iw, x + w + pad_x)
    ry1 = min(ih, y + h + pad_y)
    region = source_img[ry0:ry1, rx0:rx1]

    best = -1.0
    for scale in profile.template_scales():
        tw = max(1, round(template_img.shape[1] * scale))
        th = max(1, round(template_img.shape[0] * scale))
        if tw > region.shape[1] or th > region.shape[0]:
            continue
        resized = cv2.resize(
            template_img,
            (tw, th),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
        )
        if not np.any(np.std(resized, axis=(0, 1)) > 0):
            continue
        scores = cv2.matchTemplate(region, resized, cv2.TM_CCOEFF_NORMED)
        finite_mask = np.isfinite(scores)
        if not np.any(finite_mask):
            continue
        clean = np.where(finite_mask, scores, np.float32(-np.inf))
        _, max_val, _, _ = cv2.minMaxLoc(clean)
        best = max(best, float(max_val))
    return best


def crop_ui_template(
    image_path: str | Path,
    rect: tuple[int, int, int, int],
    output_name: str | Path,
    target_ref_size: tuple[int, int] = REFERENCE_SIZE,
    *,
    output_dir: Path = ui_config.BB_UI_TEMPLATE_DIR,
    overwrite: bool = False,
) -> CropResult:
    """Crop a text-free icon from a real screenshot and normalize to `target_ref_size`."""
    src_path = Path(image_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Screenshot tidak ditemukan: {src_path}")
    image = read_image(src_path)
    ih, iw = image.shape[:2]
    if len(rect) != 4:
        raise ValueError(f"rect wajib 4 angka (x, y, w, h), dapat {rect!r}")
    x, y, w, h = (int(v) for v in rect)
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > iw or y + h > ih:
        raise ValueError(f"rect {rect} berada di luar ukuran screenshot {(iw, ih)}.")

    crop = image[y : y + h, x : x + w]
    if not np.any(np.std(crop, axis=(0, 1)) > 0):
        raise ValueError("Crop seragam/kosong (std=0); pilih area ikon yang memiliki detail.")

    profile = ScreenProfile((iw, ih), reference_size=target_ref_size)
    out_w = max(1, round(w / profile.scale))
    out_h = max(1, round(h / profile.scale))
    if (out_w, out_h) != (w, h):
        interp = cv2.INTER_AREA if profile.scale > 1.0 else cv2.INTER_CUBIC
        normalized = cv2.resize(crop, (out_w, out_h), interpolation=interp)
    else:
        normalized = crop.copy()

    ok, encoded = cv2.imencode(".png", normalized)
    if not ok:
        raise OSError("OpenCV gagal mengenkode PNG template.")
    png_bytes = encoded.tobytes()
    digest = hashlib.sha256(png_bytes).hexdigest()

    target = _resolve_output_path(output_name, output_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        target.write_bytes(png_bytes)
    else:
        if target.exists():
            raise FileExistsError(f"Template sudah ada (gunakan overwrite=True bila sengaja): {target}")
        with target.open("xb") as handle:
            handle.write(png_bytes)

    decoded = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    score = _self_match_score(image, (x, y, w, h), decoded, profile)
    result = CropResult(
        output_path=target,
        source_size=(iw, ih),
        rect=(x, y, w, h),
        template_size=(out_w, out_h),
        sha256=digest,
        self_match_score=score,
    )
    print(
        f"Saved {target} | source={iw}x{ih} rect={(x, y, w, h)} "
        f"-> ref_size={out_w}x{out_h} | sha256={digest} | self_match={score:.4f}"
    )
    return result


def verify_screenshot(
    image_path: str | Path,
    *,
    ui_template_dir: Path = ui_config.BB_UI_TEMPLATE_DIR,
) -> dict[str, object]:
    """Run offline BB screen-state and vision diagnostics on one real screenshot."""
    src_path = Path(image_path)
    image = read_image(src_path)
    detector = BBScreenStateDetector(ui_template_dir=ui_template_dir)
    vision = BBVision(screen_detector=detector)
    army = vision.detect_army(image)
    obs = detector.classify(image, scouting_army_fn=lambda _: any(s.ready for s in army))
    base = vision.analyze_base(image)
    report: dict[str, object] = {
        "image": str(src_path),
        "screen_size": list(base.screen_size),
        "detector_available": detector.available,
        "result_available": detector.result_available,
        "scores": detector.scores(image),
        "observation": {
            "state": obs.state,
            "confidence": obs.confidence,
            "action_pos": list(obs.action_pos) if obs.action_pos else None,
            "stage": obs.stage,
        },
        "zoom_ok": base.zoom_ok,
        "hidden_bottom": base.hidden_bottom,
        "spawn_count": len(base.spawn_points),
        "army_slots": [
            {
                "name": s.name,
                "kind": s.kind,
                "count": s.count,
                "slot_pos": list(s.slot_pos),
                "ready": s.ready,
                "ability_ready": s.ability_ready,
            }
            for s in army
        ],
    }
    print(json.dumps(report, indent=2))
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline Builder Base UI template calibration helper")
    sub = parser.add_subparsers(dest="command", required=True)

    crop_cmd = sub.add_parser("crop", help="Crop a text-free UI icon normalized to reference size")
    crop_cmd.add_argument("image", type=Path, help="Path screenshot Builder Base asli")
    crop_cmd.add_argument(
        "--rect",
        nargs=4,
        type=int,
        required=True,
        metavar=("X", "Y", "W", "H"),
        help="Koordinat piksel crop (x, y, w, h) pada screenshot sumber",
    )
    crop_cmd.add_argument("--name", required=True, help="Nama file output PNG (mis. bb_home_attack_icon.png)")
    crop_cmd.add_argument(
        "--out-dir",
        type=Path,
        default=ui_config.BB_UI_TEMPLATE_DIR,
        help="Direktori tujuan template UI BB",
    )
    crop_cmd.add_argument(
        "--ref-size",
        nargs=2,
        type=int,
        default=list(REFERENCE_SIZE),
        metavar=("W", "H"),
        help="Ukuran layar referensi (default: 2400 1080)",
    )
    crop_cmd.add_argument("--overwrite", action="store_true", help="Timpa file PNG jika sudah ada")

    verify_cmd = sub.add_parser("verify", help="Uji deteksi offline pada satu screenshot asli")
    verify_cmd.add_argument("image", type=Path, help="Path screenshot Builder Base asli")
    verify_cmd.add_argument(
        "--ui-dir",
        type=Path,
        default=ui_config.BB_UI_TEMPLATE_DIR,
        help="Direktori template UI BB",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "crop":
        crop_ui_template(
            args.image,
            tuple(args.rect),  # type: ignore[arg-type]
            args.name,
            tuple(args.ref_size),  # type: ignore[arg-type]
            output_dir=args.out_dir,
            overwrite=args.overwrite,
        )
        return 0
    if args.command == "verify":
        verify_screenshot(args.image, ui_template_dir=args.ui_dir)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
