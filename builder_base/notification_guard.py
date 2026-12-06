"""Guard banner notifikasi heads-up Android (alarm, chat, sistem) di atas layar game.

Banner heads-up Android menutupi pita atas layar sehingga tap deploy di area itu
tidak sampai ke game. Modul ini dipakai pipeline Home Village (``main.py``) dan
Builder Base (``builder_base/pipeline.py``) SEBELUM analisis base.

Deteksi 100% bebas teks/bahasa (tanpa OCR): kartu notifikasi adalah persegi panjang
lebar (>= 55% lebar layar) berwarna seragam dengan saturasi rendah (abu gelap di dark
mode, putih/abu terang di light mode) dengan tepi atas-bawah tajam. Tekstur game CoC
(rumput, gua, bangunan, HUD) tidak pernah membentuk bidang datar seluas itu.

Dismiss aman: swipe ke atas mulai dari area netral kanan-atas kartu (jauh dari tombol
aksi notifikasi seperti "Tunda"/"Matikan" yang ada di kiri-bawah kartu). Dry-run tidak
pernah mengirim aksi ke device.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import time
from typing import Any

import cv2
import numpy as np

from core.contracts import BBox, Image, ScreenProfile

logger = logging.getLogger(__name__)

# ---------- Konstanta deteksi (fraksi ukuran layar; bebas resolusi) ----------

# Analisis dilakukan pada salinan kecil selebar ini (cepat & seragam lintas resolusi).
BANNER_ANALYSIS_WIDTH = 480
# Pita atas tempat banner heads-up muncul (fraksi tinggi layar).
BANNER_BAND_Y = (0.0, 0.47)
BANNER_TOP_MAX_FRAC = 0.30        # tepi atas kartu harus di atas garis ini
BANNER_MIN_WIDTH_FRAC = 0.55
BANNER_HEIGHT_FRAC = (0.12, 0.42)
# Piksel "datar": saturasi rendah + variasi lokal kecil (jendela 3x3 di skala analisis).
BANNER_MAX_SATURATION = 40        # skala OpenCV 0..255
BANNER_MAX_LOCAL_STD = 4.0
# Verifikasi isi kartu.
BANNER_MIN_FILL = 0.72            # fraksi piksel datar di dalam kotak (teks/ikon = sisanya)
BANNER_COLOR_TOL = 12             # toleransi abu terhadap warna dominan kartu
BANNER_MIN_DOMINANT = 0.65        # fraksi piksel dengan warna dominan (seragam)
BANNER_MIN_ROW_COVER = 0.80       # fraksi baris kartu yang hampir seluruhnya datar
BANNER_ROW_FLAT_FRAC = 0.60
# Perapatan kotak: baris/kolom kartu = fraksi warna dominan >= nilai ini.
BANNER_REFINE_FRAC = 0.50
# Tepi atas/bawah tajam: piksel tepat di luar kartu harus berbeda dari warna kartu.
BANNER_EDGE_OFFSET_FRAC = 0.012
BANNER_EDGE_DIFF = 18
BANNER_MIN_EDGE_CONTRAST = 0.50

# ---------- Konstanta dismiss ----------

BANNER_SWIPE_DURATION_MS = 180
BANNER_SWIPE_X_FRAC = 0.80        # area netral kanan kartu (tombol aksi ada di kiri)
BANNER_SWIPE_Y_FRAC = 0.30        # sepertiga atas kartu (di atas baris tombol)
BANNER_SETTLE_S = 0.6
BANNER_MAX_ATTEMPTS = 2

DRY_RUN_MESSAGE = "Banner notifikasi Android terdeteksi di atas layar (dry-run, tidak di-swipe)"


@dataclass
class BannerGuardResult:
    """Hasil ``guard_heads_up_banner``: frame terbaru + apakah banner sempat ada/dibersihkan."""

    frame: Any
    detected: bool = False
    cleared: bool = False
    attempts: int = 0
    bbox: BBox | None = None

    def to_dict(self) -> dict:
        box = self.bbox
        return {"detected": self.detected, "cleared": self.cleared, "attempts": self.attempts,
                "bbox": [box.x, box.y, box.w, box.h] if box else None}


def _is_bgr_frame(frame) -> bool:
    shape = getattr(frame, "shape", None)
    return (isinstance(frame, np.ndarray) and shape is not None and len(shape) == 3
            and shape[2] >= 3 and shape[0] >= 16 and shape[1] >= 16)


def _profile_insets(profile: ScreenProfile | None, width: int, height: int) -> tuple[int, int, int, int]:
    if profile is None or tuple(profile.screen_size) != (width, height):
        return (0, 0, 0, 0)
    return tuple(int(v) for v in profile.insets)  # type: ignore[return-value]


def detect_heads_up_banner(frame: Image, profile: ScreenProfile | None = None) -> BBox | None:
    """Kotak banner heads-up Android di pita atas layar, atau None.

    Bebas teks/bahasa: hanya memakai saturasi, kerataan warna, ukuran, posisi, dan
    kontras tepi atas/bawah. ``profile`` (opsional) dipakai untuk insets area aman.
    Frame bukan BGR ndarray (mis. Mock di test) -> None.
    """
    if not _is_bgr_frame(frame):
        return None
    height, width = frame.shape[:2]
    if height > width:  # portrait bukan layar game
        return None
    left, top, right, _ = _profile_insets(profile, width, height)
    scale = BANNER_ANALYSIS_WIDTH / float(width)
    sw = BANNER_ANALYSIS_WIDTH
    sh = max(16, int(round(height * scale)))
    small = cv2.resize(np.ascontiguousarray(frame[:, :, :3]), (sw, sh), interpolation=cv2.INTER_AREA)

    band_y0 = int(BANNER_BAND_Y[0] * sh)
    band_y1 = int(round(BANNER_BAND_Y[1] * sh))
    band = small[band_y0:band_y1]
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)[:, :, 1]
    mean = cv2.blur(gray, (3, 3))
    sq = cv2.blur(gray * gray, (3, 3))
    std = np.sqrt(np.maximum(sq - mean * mean, 0.0))
    flat = ((sat <= BANNER_MAX_SATURATION) & (std <= BANNER_MAX_LOCAL_STD)).astype(np.uint8)

    # Isi lubang teks/ikon di dalam kartu, lalu buang serpihan tipis.
    k = max(3, int(round(sw * 0.02)) | 1)
    closed = cv2.morphologyEx(flat, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    count, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=4)

    band_h = band.shape[0]
    best: tuple[float, BBox] | None = None
    for label in range(1, count):
        x, y, w, h, _area = (int(v) for v in stats[label])
        if w < BANNER_MIN_WIDTH_FRAC * sw or h < BANNER_HEIGHT_FRAC[0] * sh:
            continue
        refined = _refine_card(gray, sat, flat, x, y, w, h)
        if refined is None:
            continue
        x, y, w, h = refined
        if w < BANNER_MIN_WIDTH_FRAC * sw:
            continue
        if not (BANNER_HEIGHT_FRAC[0] * sh <= h <= BANNER_HEIGHT_FRAC[1] * sh):
            continue
        y_abs = band_y0 + y
        if y_abs > BANNER_TOP_MAX_FRAC * sh or y + h >= band_h - 1:
            continue  # tanpa tepi bawah di dalam pita = bukan kartu (mis. layar hitam penuh)
        score = _verify_card(gray, sat, std, flat, x, y, w, h, sh)
        if score is None:
            continue
        box = BBox(
            int(round(x / scale)), int(round(y_abs / scale)),
            max(1, int(round(w / scale))), max(1, int(round(h / scale))),
        )
        if box.x + box.w <= left or box.x >= width - right or box.y + box.h <= top:
            continue
        if best is None or score > best[0]:
            best = (score, box)
    return best[1] if best else None


def _expand_run(values: np.ndarray, seed: int, threshold: float) -> tuple[int, int] | None:
    """Rentang [lo, hi) bersambung di sekitar ``seed`` dengan ``values >= threshold``."""
    if values.size == 0 or values[seed] < threshold:
        return None
    lo = seed
    while lo > 0 and values[lo - 1] >= threshold:
        lo -= 1
    hi = seed + 1
    while hi < values.size and values[hi] >= threshold:
        hi += 1
    return lo, hi


def _refine_card(gray, sat, flat, x, y, w, h) -> tuple[int, int, int, int] | None:
    """Rapatkan kotak komponen ke baris/kolom yang didominasi warna kartu.

    Closing morfologi bisa "bocor" ke piksel datar di luar kartu; kotak dihitung ulang
    dari profil baris/kolom warna dominan sehingga tepinya tepat di tepi kartu.
    """
    roi_flat = flat[y:y + h, x:x + w].astype(bool)
    values = gray[y:y + h, x:x + w][roi_flat]
    if values.size == 0:
        return None
    card = float(np.median(values))
    dom = ((np.abs(gray - card) <= BANNER_COLOR_TOL) & (sat <= BANNER_MAX_SATURATION)).astype(np.float32)
    rows = dom[:, x:x + w].mean(axis=1)
    seed = y + int(np.argmax(rows[y:y + h]))
    run = _expand_run(rows, seed, BANNER_REFINE_FRAC)
    if run is None:
        return None
    y0, y1 = run
    cols = np.convolve(dom[y0:y1].mean(axis=0), np.ones(3, np.float32) / 3.0, mode="same")
    seed = x + int(np.argmax(cols[x:x + w]))
    run = _expand_run(cols, seed, BANNER_REFINE_FRAC)
    if run is None:
        return None
    x0, x1 = run
    return x0, y0, x1 - x0, y1 - y0


def _verify_card(gray, sat, std, flat, x, y, w, h, sh) -> float | None:
    """Skor kartu (fill * dominan) bila lolos semua uji keseragaman & tepi, else None."""
    roi_flat = flat[y:y + h, x:x + w]
    fill = float(roi_flat.mean())
    if fill < BANNER_MIN_FILL:
        return None
    roi_gray = gray[y:y + h, x:x + w]
    roi_sat = sat[y:y + h, x:x + w]
    values = roi_gray[roi_flat.astype(bool)]
    if values.size == 0:
        return None
    card = float(np.median(values))
    dominant_mask = (np.abs(roi_gray - card) <= BANNER_COLOR_TOL) & (roi_sat <= BANNER_MAX_SATURATION)
    dominant = float(dominant_mask.mean())
    if dominant < BANNER_MIN_DOMINANT:
        return None
    # Hampir setiap baris kartu harus didominasi warna kartu (bukan blob tak beraturan).
    row_cover = float((dominant_mask.mean(axis=1) >= BANNER_ROW_FLAT_FRAC).mean())
    if row_cover < BANNER_MIN_ROW_COVER:
        return None
    # Tepi tajam atas & bawah: piksel tepat di luar kartu jelas berbeda (terang, warna,
    # atau tekstur) dari warna kartu yang datar.
    off = max(2, int(round(BANNER_EDGE_OFFSET_FRAC * sh)))
    cols = slice(x + w // 10, x + w - w // 10)
    for row in (y - off, y + h - 1 + off):
        if row < 0:
            continue  # kartu menempel tepi atas layar: tepi atas tidak bisa diuji
        if row >= gray.shape[0]:
            return None
        differs = ((np.abs(gray[row, cols] - card) > BANNER_EDGE_DIFF)
                   | (sat[row, cols] > BANNER_MAX_SATURATION)
                   | (std[row, cols] > BANNER_MAX_LOCAL_STD))
        contrast = float(differs.mean())
        if contrast < BANNER_MIN_EDGE_CONTRAST:
            return None
    return fill * dominant


def swipe_dismiss_points(box: BBox) -> tuple[int, int, int, int]:
    """(x1, y1, x2, y2) swipe ke atas dari area netral kanan-atas kartu."""
    cx = box.x + int(round(box.w * BANNER_SWIPE_X_FRAC))
    cy = box.y + int(round(box.h * BANNER_SWIPE_Y_FRAC))
    return cx, cy, cx, max(4, box.y // 2)


def guard_heads_up_banner(
    device,
    frame: Image,
    *,
    dry_run: bool = True,
    max_attempts: int = BANNER_MAX_ATTEMPTS,
    settle_s: float = BANNER_SETTLE_S,
    sleep: Callable[[float], None] = time.sleep,
    profile: ScreenProfile | None = None,
) -> BannerGuardResult:
    """Deteksi + (live) swipe-dismiss banner; detail lengkap untuk JSON siklus.

    Tanpa banner: 0 aksi device. Dry-run: hanya log warning, 0 aksi device.
    Live: swipe ke atas, tunggu ``settle_s``, screenshot ulang; maks ``max_attempts``.
    Error device saat dismiss dicatat dan frame terakhir dikembalikan (tidak memutus siklus).
    """
    try:
        box = detect_heads_up_banner(frame, profile)
    except Exception as exc:  # noqa: BLE001 - guard tidak boleh menghentikan bot
        logger.warning("Deteksi banner notifikasi gagal: %s", exc)
        return BannerGuardResult(frame)
    if box is None:
        return BannerGuardResult(frame)
    result = BannerGuardResult(frame, detected=True, bbox=box)
    if dry_run:
        logger.warning("%s; kotak=%s", DRY_RUN_MESSAGE, (box.x, box.y, box.w, box.h))
        return result
    current = box
    for attempt in range(1, max(0, int(max_attempts)) + 1):
        x1, y1, x2, y2 = swipe_dismiss_points(current)
        logger.warning(
            "Banner notifikasi Android menutupi layar (kotak=%s); swipe-dismiss ke atas "
            "(%d,%d)->(%d,%d) percobaan %d/%d",
            (current.x, current.y, current.w, current.h), x1, y1, x2, y2, attempt, max_attempts,
        )
        result.attempts = attempt
        try:
            device.swipe(x1, y1, x2, y2, duration_ms=BANNER_SWIPE_DURATION_MS)
            if settle_s > 0:
                sleep(settle_s)
            result.frame = device.screenshot()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Swipe-dismiss banner notifikasi gagal: %s", exc)
            return result
        try:
            current = detect_heads_up_banner(result.frame, profile)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Deteksi ulang banner notifikasi gagal: %s", exc)
            return result
        if current is None:
            result.cleared = True
            logger.info("Banner notifikasi Android berhasil disingkirkan (percobaan %d)", attempt)
            return result
    logger.warning("Banner notifikasi Android masih ada setelah %d percobaan swipe", result.attempts)
    return result


def clear_heads_up_banner(
    device,
    frame: Image,
    *,
    dry_run: bool = True,
    max_attempts: int = BANNER_MAX_ATTEMPTS,
    settle_s: float = BANNER_SETTLE_S,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[Image, bool]:
    """``(latest_frame, cleared)``; lihat ``guard_heads_up_banner``."""
    result = guard_heads_up_banner(device, frame, dry_run=dry_run, max_attempts=max_attempts,
                                   settle_s=settle_s, sleep=sleep)
    return result.frame, result.cleared
