"""Kumpulin screenshot base musuh otomatis: screenshot -> tap Next -> tunggu -> ulang.

Pakai (dari root repo, pastikan sudah di layar scouting base musuh):
    .venv\\Scripts\\python.exe tools\\collect_bases.py --next 2150 880 --count 50

Tekan Ctrl+C kapan aja buat berhenti.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def adb(serial: str | None) -> list[str]:
    return ["adb", "-s", serial] if serial else ["adb"]


def capture(serial: str | None) -> bytes:
    out = subprocess.run(adb(serial) + ["exec-out", "screencap", "-p"],
                         check=True, capture_output=True).stdout
    if not out.startswith(PNG_MAGIC):
        raise RuntimeError("Output screencap bukan PNG valid. Cek `adb devices`.")
    return out


def tap(x: int, y: int, serial: str | None) -> None:
    subprocess.run(adb(serial) + ["shell", "input", "tap", str(x), str(y)], check=True)


def next_index(out_dir: Path, prefix: str) -> int:
    nums = [int(p.stem.split("_")[-1]) for p in out_dir.glob(f"{prefix}_*.png")
            if p.stem.split("_")[-1].isdigit()]
    return max(nums, default=0) + 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--next", nargs=2, type=int, metavar=("X", "Y"),
                    help="Koordinat tombol Next. Kosongkan = cuma 1 screenshot, tanpa tap.")
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--delay", type=float, default=6.0,
                    help="Detik nunggu setelah Next (animasi awan + base kebuka).")
    ap.add_argument("--out", default="tests/fixtures/bases")
    ap.add_argument("--prefix", default="base")
    ap.add_argument("--serial", default=None, help="Serial HP kalau ada >1 device.")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = next_index(out_dir, args.prefix)
    total = args.count if args.next else 1

    try:
        for n in range(total):
            path = out_dir / f"{args.prefix}_{start + n:03d}.png"
            path.write_bytes(capture(args.serial))
            print(f"[{n + 1}/{total}] {path}")
            if args.next and n < total - 1:
                tap(*args.next, args.serial)
                time.sleep(args.delay)
    except KeyboardInterrupt:
        print("\nBerhenti.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
