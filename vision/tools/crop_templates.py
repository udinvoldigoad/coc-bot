"""Interactive, icon-only template preparation from real screenshots.

Run from the repository root:
    python -m vision.tools.crop_templates tests/fixtures/bases/base_001.png

Enter/Space accepts the rectangle; C resets; Esc cancels the selection.
Only select an icon or a single digit, never a localized word or unit count.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.contracts import ScreenProfile
from vision import config


def read_image(path: Path) -> np.ndarray:
    """imdecode supports Windows paths containing non-ASCII characters."""
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Bukan gambar yang bisa dibaca: {path}")
    return image


def save_template(
    image: np.ndarray, source: Path, roi: tuple[int, int, int, int],
    name: str, category: str, label: str, output: Path,
) -> Path:
    """Save a genuine screenshot crop, normalized to reference UI size.

    Existing templates are never overwritten. The manifest records the original
    pixel rectangle so a reviewer can reproduce each crop from its fixture.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Nama hanya boleh huruf ASCII, angka, underscore, dan minus.")
    if category not in config.CATEGORIES:
        raise ValueError(f"Kategori tidak dikenal: {category}")
    if category.endswith("digit") and (len(label) != 1 or label not in "0123456789"):
        raise ValueError("Label digit harus satu angka 0-9.")
    if not label.strip():
        raise ValueError("Label tidak boleh kosong.")
    x, y, w, h = roi
    ih, iw = image.shape[:2]
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > iw or y + h > ih:
        raise ValueError("ROI harus berada seluruhnya dalam screenshot.")
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{name}.png"
    manifest_path = output / config.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"templates": []}
    if target.exists() or any(t["name"] == name for t in manifest["templates"]):
        raise FileExistsError(f"Template sudah ada, gunakan nama varian lain: {name}")
    crop = image[y:y + h, x:x + w]
    profile = ScreenProfile((iw, ih))
    size = (max(1, round(w / profile.scale)), max(1, round(h / profile.scale)))
    if size != (w, h):
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA if profile.scale > 1 else cv2.INTER_CUBIC)
    ok, encoded = cv2.imencode(".png", crop)
    if not ok:
        raise OSError("OpenCV gagal menulis PNG.")
    try:
        source_name = source.resolve().relative_to(config.PACKAGE_DIR.parent).as_posix()
    except ValueError:
        source_name = str(source.resolve())
    record = dict(name=name, category=category, label=label, path=target.name,
                  source=source_name, source_size=[iw, ih], roi=list(roi))
    manifest["templates"].append(record)
    # Exclusive creation protects previous crops even if two sessions run together.
    with target.open("xb") as handle:
        handle.write(encoded.tobytes())
    temporary = manifest_path.with_suffix(".json.tmp")
    try:
        temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(manifest_path)
    except Exception:
        target.unlink()
        raise
    return target


def select_roi(image: np.ndarray, region: tuple[int, int, int, int] | None = None) -> tuple[int, int, int, int] | None:
    ih, iw = image.shape[:2]
    ox, oy, rw, rh = region or (0, 0, iw, ih)
    if min(ox, oy) < 0 or min(rw, rh) <= 0 or ox + rw > iw or oy + rh > ih:
        raise ValueError("--region di luar screenshot.")
    view = image[oy:oy + rh, ox:ox + rw]
    max_w, max_h = config.CROP_WINDOW_SIZE
    ratio = min(1.0, max_w / rw, max_h / rh)
    display = cv2.resize(view, (round(rw * ratio), round(rh * ratio)))
    title = "Ikon/digit saja | ENTER: pilih | C: reset | ESC: batal"
    try:
        x, y, w, h = cv2.selectROI(title, display, showCrosshair=True, fromCenter=False)
    finally:
        cv2.destroyAllWindows()
    if w == 0 or h == 0:
        return None
    # Map both edges using actual rounded display dimensions.
    x1, y1 = round(x * rw / display.shape[1]), round(y * rh / display.shape[0])
    x2, y2 = round((x + w) * rw / display.shape[1]), round((y + h) * rh / display.shape[0])
    return ox + x1, oy + y1, x2 - x1, y2 - y1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fixture", type=Path, help="Screenshot asli dari tests/fixtures/.")
    parser.add_argument("--name", help="Nama file unik, misalnya troop_dragon_v1.")
    parser.add_argument("--category", choices=config.CATEGORIES)
    parser.add_argument("--label", help="Nama unit/defense atau satu digit; TH gunakan TownHall.")
    parser.add_argument("--out", type=Path, default=config.TEMPLATE_DIR)
    parser.add_argument("--region", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                        help="Perbesar area asli agar crop ikon kecil/digit lebih presisi.")
    args = parser.parse_args(argv)
    try:
        image = read_image(args.fixture)
        print("Crop ikon saja tanpa teks. Untuk digit, crop tepat satu angka beserta outline-nya.")
        while True:
            roi = select_roi(image, tuple(args.region) if args.region else None)
            if roi is None:
                print("Selesai tanpa menyimpan pilihan yang dibatalkan.")
                return 0
            name = args.name or input("Nama template (kosong = selesai): ").strip()
            if not name:
                return 0
            category = args.category or input(f"Kategori {config.CATEGORIES}: ").strip()
            label = args.label or input("Label (TownHall / dragon / Cannon / digit 0-9 / ...): ").strip()
            saved = False
            try:
                path = save_template(image, args.fixture, roi, name, category, label, args.out)
                print(f"Tersimpan: {path} | ROI asli: {roi}")
                saved = True
            except (ValueError, FileExistsError) as exc:
                print(f"Tidak disimpan: {exc}")
            if args.name:
                return 0 if saved else 1
    except (OSError, ValueError, cv2.error) as exc:
        print(f"Gagal: {exc}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nDibatalkan.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
