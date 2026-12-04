import logging
from dataclasses import replace
from pathlib import Path

import cv2
import pytest

from core.contracts import Loot, ScreenProfile
from core.fakes import FakeDevice, FakeVision, sample_base
from executor.config import NEXT_DELAY_S
from executor.loot_filter import find_base, loot_ok, next_button_pos, skip_base


@pytest.fixture(scope="module")
def frame():
    image = cv2.imread(str(Path(__file__).parent / "fixtures/bases/base_001.png"))
    assert image is not None
    return image


@pytest.mark.parametrize(
    ("loot", "thresholds", "expected"),
    [
        (Loot(150_000, 150_000, 500), (150_000, 150_000, 500), True),
        (Loot(149_999, 150_001, 501), (150_000, 150_000, 500), False),
        (Loot(150_001, 149_999, 501), (150_000, 150_000, 500), False),
        (Loot(150_001, 150_001, 499), (150_000, 150_000, 500), False),
        (Loot(150_001, 150_001), (150_000, 150_000, 0), True),
        (Loot(), (0, 0, 0), True),
        (Loot(elixir=100), (0, 100, 0), True),
        (Loot(dark_elixir=100), (0, 0, 100), True),
    ],
)
def test_loot_ok_requires_every_enabled_threshold(loot, thresholds, expected):
    assert loot_ok(loot, *thresholds) is expected


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((2400, 1080), (2140, 775)),
        ((2340, 1080), (2080, 775)),
        ((1920, 1080), (1660, 775)),
        ((1600, 720), (1427, 517)),
    ],
)
def test_next_button_stays_anchored_to_bottom_right(size, expected):
    assert next_button_pos(ScreenProfile(size)) == expected


def test_next_button_uses_calibrated_scale_and_insets():
    profile = ScreenProfile((1920, 1080), ui_scale=0.8, insets=(10, 20, 30, 40))
    assert next_button_pos(profile) == (1682, 796)


def test_skip_defaults_to_dry_run_without_tap_or_delay(monkeypatch, caplog):
    device = FakeDevice()
    sleeps = []
    monkeypatch.setattr("executor.loot_filter.time.sleep", sleeps.append)
    with caplog.at_level(logging.INFO):
        skip_base(device, ScreenProfile((2400, 1080)))
    assert device.calls == []
    assert sleeps == []
    assert "akan skip base: tap Next di (2140,775)" in caplog.text


def test_skip_live_taps_fake_device_then_waits(monkeypatch):
    device = FakeDevice(screen_size=(1920, 1080))
    sleeps = []
    monkeypatch.setattr("executor.loot_filter.time.sleep", sleeps.append)
    skip_base(device, ScreenProfile((1920, 1080)), dry_run=False)
    assert device.taps == [(1660, 775)]
    assert sleeps == [NEXT_DELAY_S]


def test_find_base_returns_original_image_and_qualifying_analysis(frame):
    device = FakeDevice(frames=[frame])
    base = sample_base(zoom_ok=False)
    vision = FakeVision(base)
    result = find_base(device, vision, ScreenProfile((2400, 1080)))
    assert result is not None
    assert result[0] is frame
    assert result[1] is base
    assert [call.name for call in device.calls] == ["screenshot"]


def test_find_base_dry_run_stops_after_logging_first_skip(frame, caplog):
    device = FakeDevice(frames=[frame])
    vision = FakeVision(replace(sample_base(), loot=Loot()))
    with caplog.at_level(logging.INFO):
        result = find_base(device, vision, ScreenProfile((2400, 1080)))
    assert result is None
    assert device.taps == []
    assert len(vision.analyzed) == 1
    assert "akan skip base" in caplog.text


@pytest.mark.parametrize("max_skips", [0, 1, 3])
def test_find_base_stops_at_skip_limit(frame, monkeypatch, max_skips):
    device = FakeDevice(frames=[frame])
    vision = FakeVision(replace(sample_base(), loot=Loot()))
    monkeypatch.setattr("executor.loot_filter.time.sleep", lambda _: None)
    assert find_base(
        device, vision, ScreenProfile((2400, 1080)),
        dry_run=False, max_skips=max_skips,
    ) is None
    assert device.taps == [(2140, 775)] * max_skips
    assert len(vision.analyzed) == max_skips + 1


def test_find_base_accepts_base_after_last_allowed_skip(frame, monkeypatch):
    device = FakeDevice(frames=[frame])
    poor = replace(sample_base(), loot=Loot())
    rich = replace(sample_base(), loot=Loot(200_000, 300_000, 400))
    vision = FakeVision([poor, rich])
    monkeypatch.setattr("executor.loot_filter.time.sleep", lambda _: None)
    result = find_base(
        device, vision, ScreenProfile((2400, 1080)), dry_run=False,
        max_skips=1, min_gold=200_000, min_elixir=300_000, min_dark=400,
    )
    assert result is not None
    assert result[1] is rich
    assert device.taps == [(2140, 775)]
    assert len(vision.analyzed) == 2


def test_find_base_rejects_negative_skip_limit():
    device = FakeDevice()
    with pytest.raises(ValueError, match="max_skips"):
        find_base(device, FakeVision(), ScreenProfile((2400, 1080)), max_skips=-1)
    assert device.calls == []
