"""Deployment regressions on real frames, including faded and lava outlines."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.contracts import BaseAnalysis, Corner, ScreenProfile, Side
from strategy.geometry import line_points
from vision import config
from vision.boundary import _spawn_envelopes, analyze_boundary
from vision.tools.crop_templates import read_image


BASES = sorted((config.FIXTURE_DIR / "bases").glob("*.png"))
ZOOMED = sorted((config.FIXTURE_DIR / "bases_zoomed").glob("*.png"))
LOCAL = Path(r"D:\Orca-Project\Clash-of-Clans-AutoPilot\integration\debug_out\user_uploads")
UPPER = (Side.TOP_LEFT, Side.TOP_RIGHT)


@lru_cache(maxsize=80)
def _analysis(path, size=None):
    image = read_image(path)
    if size is not None:
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    profile = ScreenProfile(image.shape[1::-1])
    return profile, analyze_boundary(image, profile)


def _outward(pos, side, profile):
    w, h = profile.screen_size
    x, y = pos[0] - w / 2, pos[1] - h / 2
    u, v = y - .75 * x, y + .75 * x
    return {Side.TOP_RIGHT: -u, Side.BOTTOM_LEFT: u,
            Side.TOP_LEFT: -v, Side.BOTTOM_RIGHT: v}[side] / profile.scale


def _assert_safe_geometry(profile, spawns):
    w, h = profile.screen_size
    _, army_top = profile.to_screen((0, config.ARMY_TOP), Corner.BOTTOM_LEFT)
    assert spawns
    assert [sp.id for sp in spawns] == list(range(len(spawns)))
    for sp in spawns:
        x, y = sp.pos
        assert 0 < x < w and 0 < y < army_top
        assert y <= .72 * h if sp.side in UPPER else y >= .35 * h
        # Independent geometric guard against the inner-wall/center regressions.
        assert _outward(sp.pos, sp.side, profile) > 500
        for a, b, c, d in config.BOUNDARY_UI_MASKS:
            corner = profile.nearest_corner(((a + c) // 2, (b + d) // 2))
            ax, ay = profile.to_screen((a, b), corner)
            bx, by = profile.to_screen((c, d), corner)
            assert not (ax <= x <= bx and ay <= y <= by)
    for side in Side:
        ordered = sorted((s for s in spawns if s.side == side), key=lambda s: s.pos)
        distances = [_outward(s.pos, side, profile) for s in ordered]
        if len(ordered) < 2:
            continue
        assert max(distances) - min(distances) <= 2 / profile.scale
        # Planner chords must remain on the same outer support, including taps
        # between the sparse vision samples (not merely at their endpoints).
        base = BaseAnalysis(profile.screen_size, None, True, True, spawn_points=spawns)
        chord = line_points(ordered, 3, base, [])
        chord += [tuple(np.rint(p).astype(int)) for p in
                  np.linspace(ordered[0].pos, ordered[-1].pos, 50)]
        assert chord
        assert all(_outward(p, side, profile) >= min(distances) - 2 / profile.scale for p in chord)


def test_fixture_inventory_is_complete():
    assert len(BASES) == 52
    assert len(ZOOMED) == 6


@pytest.mark.parametrize("path", BASES, ids=lambda p: p.stem)
@pytest.mark.parametrize("size", [None, (1200, 540)], ids=["original", "half"])
def test_all_full_bases_keep_zoom_occlusion_and_outer_spawns(path, size):
    profile, (zoom_ok, hidden, spawns, _) = _analysis(path, size)
    assert zoom_ok is True
    assert hidden is True
    _assert_safe_geometry(profile, spawns)


@pytest.mark.parametrize("path", ZOOMED, ids=lambda p: p.stem)
@pytest.mark.parametrize("size", [None, (1200, 540)], ids=["original", "half"])
def test_all_zoomed_bases_still_rejected(path, size):
    _, (zoom_ok, hidden, _, _) = _analysis(path, size)
    assert zoom_ok is False
    assert hidden is True


@pytest.mark.parametrize("name", ["base_001", "base_005", "base_026", "base_027", "base_049"])
def test_regression_bases_have_at_least_three_upper_spawns(name):
    _, (_, _, spawns, _) = _analysis(config.FIXTURE_DIR / "bases" / f"{name}.png")
    assert sum(sp.side in UPPER for sp in spawns) >= 3


@pytest.mark.parametrize("name", ["base_026", "base_027", "base_049"])
def test_reduced_real_frames_preserve_outer_spawns(name):
    profile, (zoom_ok, hidden, spawns, _) = _analysis(
        config.FIXTURE_DIR / "bases" / f"{name}.png", (1200, 540))
    assert zoom_ok and hidden
    _assert_safe_geometry(profile, spawns)
    assert sum(sp.side in UPPER for sp in spawns) >= 3


def test_faded_outline_fallback_requires_verified_zoom(monkeypatch):
    image = read_image(BASES[0])
    monkeypatch.setattr(cv2, "HoughLinesP", lambda *a, **kw: None)
    profile = ScreenProfile(image.shape[1::-1])
    assert _spawn_envelopes(image, profile, zoom_ok=False) == []
    spawns = _spawn_envelopes(image, profile, zoom_ok=True)
    _assert_safe_geometry(profile, spawns)


def test_faded_base_026_avoids_isolated_outer_builder_hut():
    profile, (_, _, spawns, _) = _analysis(config.FIXTURE_DIR / "bases/base_026.png")
    # Manually reviewed hut at the right village tip, beyond the main wall.
    assert all(np.hypot(s.pos[0] - 2015, s.pos[1] - 490) > 45 for s in spawns)
    assert not any(s.side == Side.BOTTOM_LEFT and s.pos[1] < 200 for s in spawns)


@pytest.mark.parametrize("name", ["live3c_k9_001", "live_farm1_001",
                                  "live_3c_run2_001", "live_3c_run3_001"])
def test_optional_local_live_frames_use_outer_envelope(name):
    path = LOCAL / f"{name}.png"
    if not path.exists():
        pytest.skip("Local live screenshot is not committed")
    profile, (zoom_ok, hidden, spawns, _) = _analysis(path)
    assert zoom_ok and hidden
    _assert_safe_geometry(profile, spawns)
    right = [s for s in spawns if s.side == Side.TOP_RIGHT]
    assert len(right) >= 3
    # The rejected lava-wall taps had outward coordinates only 450..540.
    # Reviewed outer red runs in these four live frames lie beyond that band.
    assert all(_outward(s.pos, s.side, profile) >= 650 for s in right)


def test_optional_faded_live_outline_does_not_need_legacy_hue_band(monkeypatch):
    path = LOCAL / "live3c_k9_001.png"
    if not path.exists():
        pytest.skip("Local live screenshot is not committed")
    image = read_image(path)
    # Disable the legacy HSV path, without altering the real screenshot or
    # permitting the calibrated fallback. The thin local-red path must work.
    monkeypatch.setattr(config, "DEPLOY_HSV_LOW", (179, 255, 255))
    monkeypatch.setattr(config, "DEPLOY_HSV_HIGH", (179, 255, 255))
    profile = ScreenProfile(image.shape[1::-1])
    spawns = _spawn_envelopes(image, profile, zoom_ok=False)
    right = [s for s in spawns if s.side == Side.TOP_RIGHT]
    assert len(right) >= 3
    assert all(_outward(s.pos, s.side, profile) >= 650 for s in right)
