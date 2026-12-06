"""Guard banner notifikasi heads-up Android (builder_base/notification_guard.py).

Positif memakai screenshot live nyata (banner "Alarm" Android) dari folder debug_out repo
utama yang TIDAK di-commit; test itu di-skip bila file tidak ada. Negatif memakai 52
fixture HV yang di-commit (selalu jalan) + raw BB bersih di debug_out (skip bila tidak ada).
Tidak ada gambar sintetis; tidak ada tap ke HP (device = Mock / FakeDevice).
"""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from builder_base import notification_guard as ng
from core.contracts import BBox, ScreenProfile
from core.fakes import FakeDevice

ROOT = Path(__file__).resolve().parent
HV_BASES = sorted((ROOT / "fixtures" / "bases").glob("*.png"))
LIVE_DEBUG = Path(r"D:\Poject-2026\Clash-of-Clans-AutoPilot\debug_out")
BANNER_RAW = LIVE_DEBUG / "bb_pro_live_2" / "raw" / "bb_raw_20261206_035941_75566ac9_stage_1.png"
CLEAN_BB_RAWS = sorted(
    p for d in ("bb_pro_live_2", "bb_pro_live", "bb_live_2")
    for p in (LIVE_DEBUG / d / "raw").glob("bb_raw_*.png") if "75566ac9" not in p.name
)
# Kartu banner nyata pada 2400x1080 (diukur dari piksel: abu (51,51,51) solid).
TRUE_BANNER = (137, 92, 2236, 313)
SIZES = [(2400, 1080), (1600, 720), (1200, 540)]

needs_banner = pytest.mark.skipif(not BANNER_RAW.is_file(), reason="screenshot live banner tidak tersedia")


@pytest.fixture(scope="module")
def banner_frame():
    if not BANNER_RAW.is_file():
        pytest.skip("screenshot live banner tidak tersedia")
    image = cv2.imread(str(BANNER_RAW))
    assert image is not None
    return image


@pytest.fixture(scope="module")
def hv_frame():
    image = cv2.imread(str(HV_BASES[0]))
    assert image is not None
    return image


def resized(image, size):
    if (image.shape[1], image.shape[0]) == size:
        return image
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def iou(a: BBox, b: tuple[int, int, int, int]) -> float:
    bx, by, bw, bh = b
    x0, y0 = max(a.x, bx), max(a.y, by)
    x1, y1 = min(a.x + a.w, bx + bw), min(a.y + a.h, by + bh)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / float(a.w * a.h + bw * bh - inter)


# ---------- Deteksi ----------

@needs_banner
@pytest.mark.parametrize("size", SIZES)
def test_detects_real_android_alarm_banner_at_all_resolutions(banner_frame, size):
    frame = resized(banner_frame, size)
    box = ng.detect_heads_up_banner(frame)
    assert box is not None
    k = size[0] / 2400
    expected = tuple(int(round(v * k)) for v in TRUE_BANNER)
    assert iou(box, expected) > 0.9
    w, h = size
    assert box.w >= 0.55 * w and 0.12 * h <= box.h <= 0.42 * h
    assert 0.05 * h <= box.y and box.y + box.h <= 0.45 * h


@needs_banner
def test_detect_accepts_matching_screen_profile(banner_frame):
    assert ng.detect_heads_up_banner(banner_frame, ScreenProfile((2400, 1080))) is not None


@pytest.mark.parametrize("path", HV_BASES, ids=lambda p: p.name)
def test_no_false_positive_on_home_village_fixtures(path):
    image = cv2.imread(str(path))
    assert image is not None
    assert ng.detect_heads_up_banner(image) is None


def test_hv_fixture_count():
    assert len(HV_BASES) == 52


@pytest.mark.skipif(not CLEAN_BB_RAWS, reason="raw BB live bersih tidak tersedia")
def test_no_false_positive_on_clean_builder_base_raws():
    hits = []
    for path in CLEAN_BB_RAWS:
        image = cv2.imread(str(path))
        for size in SIZES:
            if ng.detect_heads_up_banner(resized(image, size)) is not None:
                hits.append((path.name, size))
    assert hits == []


@pytest.mark.parametrize("frame", [
    None, "frame", Mock(), np.zeros((10, 10, 3), np.uint8),
    np.zeros((1080, 2400, 3), np.uint8),               # FakeDevice default (hitam)
    np.full((1080, 2400, 3), 255, np.uint8),
    np.zeros((2400, 1080, 3), np.uint8),               # portrait
    np.zeros((1080, 2400), np.uint8),                  # grayscale
])
def test_non_game_or_invalid_frames_return_none(frame):
    assert ng.detect_heads_up_banner(frame) is None


def test_swipe_points_start_on_neutral_right_side_and_go_up():
    box = BBox(140, 95, 2230, 310)
    x1, y1, x2, y2 = ng.swipe_dismiss_points(box)
    assert x1 == x2 and box.x + box.w * 0.6 < x1 < box.x + box.w
    assert box.y < y1 < box.y + box.h * 0.5
    assert y2 == max(4, box.y // 2) and y2 < box.y


# ---------- clear_heads_up_banner ----------

def test_clear_without_banner_touches_no_device(hv_frame):
    device = Mock()
    sleep = Mock()
    frame, cleared = ng.clear_heads_up_banner(device, hv_frame, dry_run=False, sleep=sleep)
    assert frame is hv_frame and cleared is False
    assert device.mock_calls == [] and sleep.call_count == 0


@needs_banner
def test_clear_dry_run_only_warns(banner_frame, caplog):
    device = Mock()
    sleep = Mock()
    with caplog.at_level(logging.WARNING, logger="builder_base.notification_guard"):
        frame, cleared = ng.clear_heads_up_banner(device, banner_frame, sleep=sleep)
    assert frame is banner_frame and cleared is False
    assert device.mock_calls == [] and sleep.call_count == 0
    assert ng.DRY_RUN_MESSAGE in caplog.text


@needs_banner
def test_clear_live_swipes_up_until_banner_gone(banner_frame, hv_frame):
    device = FakeDevice([hv_frame])
    sleep = Mock()
    box = ng.detect_heads_up_banner(banner_frame)
    frame, cleared = ng.clear_heads_up_banner(device, banner_frame, dry_run=False, sleep=sleep)
    assert cleared is True and frame is hv_frame
    cx, cy, _, ey = ng.swipe_dismiss_points(box)
    assert device.swipes == [(cx, cy, cx, max(4, box.y // 2), 180)]
    assert ey < box.y and not device.taps
    sleep.assert_called_once_with(0.6)
    assert [c.name for c in device.calls] == ["swipe", "screenshot"]


@needs_banner
def test_clear_live_gives_up_after_max_attempts(banner_frame):
    device = FakeDevice([banner_frame])  # banner tetap ada
    sleep = Mock()
    result = ng.guard_heads_up_banner(device, banner_frame, dry_run=False, sleep=sleep)
    assert result.detected and not result.cleared and result.attempts == 2
    assert len(device.swipes) == 2 and not device.taps
    assert [c.name for c in device.calls] == ["swipe", "screenshot"] * 2
    assert sleep.call_count == 2
    frame, cleared = ng.clear_heads_up_banner(FakeDevice([banner_frame]), banner_frame,
                                              dry_run=False, max_attempts=1, sleep=sleep)
    assert cleared is False and frame is banner_frame


def test_clear_live_with_mocked_detection(monkeypatch, hv_frame):
    box = BBox(100, 80, 1800, 300)
    detect = Mock(side_effect=[box, box, None])
    monkeypatch.setattr(ng, "detect_heads_up_banner", detect)
    device = FakeDevice([hv_frame])
    sleep = Mock()
    result = ng.guard_heads_up_banner(device, hv_frame, dry_run=False, sleep=sleep, settle_s=0.25)
    assert result.cleared and result.attempts == 2 and result.bbox == box
    assert len(device.swipes) == 2
    assert all(s[4] == ng.BANNER_SWIPE_DURATION_MS and s[3] == 40 for s in device.swipes)
    assert sleep.call_args_list == [((0.25,),), ((0.25,),)]
    assert result.to_dict() == {"detected": True, "cleared": True, "attempts": 2,
                                "bbox": [100, 80, 1800, 300]}


def test_clear_live_device_error_is_swallowed(monkeypatch, hv_frame, caplog):
    monkeypatch.setattr(ng, "detect_heads_up_banner", Mock(return_value=BBox(0, 50, 1500, 250)))
    device = Mock()
    device.swipe.side_effect = RuntimeError("adb putus")
    with caplog.at_level(logging.WARNING):
        frame, cleared = ng.clear_heads_up_banner(device, hv_frame, dry_run=False, sleep=Mock())
    assert frame is hv_frame and cleared is False
    device.screenshot.assert_not_called()
    assert "adb putus" in caplog.text


def test_detection_error_never_breaks_guard(monkeypatch, hv_frame):
    monkeypatch.setattr(ng, "detect_heads_up_banner", Mock(side_effect=ValueError("rusak")))
    device = Mock()
    result = ng.guard_heads_up_banner(device, hv_frame, dry_run=False, sleep=Mock())
    assert result.frame is hv_frame and not result.detected
    assert device.mock_calls == []
