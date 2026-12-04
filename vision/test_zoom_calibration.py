"""Calibration guards use real frames; algebra tests contain no fake imagery."""

import threading

import cv2
import pytest

from core.contracts import Corner, ScreenProfile, Side
from vision import config
from vision.boundary import analyze_boundary, landmark_scores, oversized_landmark, zoom_from_upper_edges
from vision.tools.crop_templates import read_image


def test_hidden_bottom_edges_not_required_for_zoom():
    # Upper-line measurements taken from the actual pre-calibration base_001.
    upper = {
        Side.TOP_LEFT: (-0.7533818029291481, 866.1836091789296),
        Side.TOP_RIGHT: (0.7536231884057971, -996.6014492753624),
    }
    assert zoom_from_upper_edges(upper, ScreenProfile((2400, 1080)))


@pytest.mark.parametrize("fits", [
    {},
    {Side.TOP_LEFT: (-.75, 850)},
    {Side.TOP_LEFT: (.75, 850), Side.TOP_RIGHT: (.75, -950)},
    {Side.TOP_LEFT: (-.75, float("nan")), Side.TOP_RIGHT: (.75, -950)},
    # Excessive projected top crop remains rejected beyond the calibration.
    {Side.TOP_LEFT: (-.75, 500), Side.TOP_RIGHT: (.75, -1300)},
    # Top is visible, but the projected lateral edges exceed the viewport.
    {Side.TOP_LEFT: (-.75, 400), Side.TOP_RIGHT: (.75, -1400)},
])
def test_missing_invalid_or_excessively_clipped_geometry_is_rejected(fits):
    assert not zoom_from_upper_edges(fits, ScreenProfile((2400, 1080)))


def test_rejects_lateral_crop_even_with_visible_top():
    fits = {Side.TOP_LEFT: (-.75, 1000), Side.TOP_RIGHT: (.75, -800)}
    # Same measured lines with a narrower viewport: the right edge no longer fits.
    assert not zoom_from_upper_edges(fits, ScreenProfile((1700, 1080)))


def test_resized_actual_frame_keeps_zoom_and_occlusion_flags():
    image = read_image(config.FIXTURE_DIR / "bases/base_001.png")
    reduced = cv2.resize(image, (1200, 540), interpolation=cv2.INTER_AREA)
    zoom_ok, hidden, spawns, _ = analyze_boundary(reduced, ScreenProfile((1200, 540)))
    assert zoom_ok and hidden and spawns


@pytest.mark.parametrize("name", ["zoom_001", "zoom_002", "zoom_003", "zoom_005"])
def test_resized_zoomed_frame_rejects_internal_edge_fits(name):
    image = read_image(config.FIXTURE_DIR / f"bases_zoomed/{name}.png")
    reduced = cv2.resize(image, (1200, 540), interpolation=cv2.INTER_AREA)
    zoom_ok, hidden, _, _ = analyze_boundary(reduced, ScreenProfile((1200, 540)))
    assert not zoom_ok
    assert hidden


def _reduced(name):
    image = read_image(config.FIXTURE_DIR / name)
    image = cv2.resize(image, (1200, 540), interpolation=cv2.INTER_AREA)
    profile = ScreenProfile((1200, 540))
    _, army_top = profile.to_screen((0, config.ARMY_TOP), Corner.BOTTOM_LEFT)
    return image, profile, army_top


# Closest calibration cases: zoom_005@1200 has the lowest coarse score of a
# firing scale; base_001@1200 has the highest non-firing mortar score.
@pytest.mark.parametrize("name", ["bases_zoomed/zoom_005.png", "bases_zoomed/zoom_003.png",
                                  "bases/base_001.png"])
def test_coarse_to_fine_matches_exhaustive_full_resolution(name):
    image, profile, army_top = _reduced(name)
    exhaustive = landmark_scores(image, profile, army_top, exhaustive=True)
    cascade = landmark_scores(image, profile, army_top)
    thresholds = {path.stem: threshold for path, threshold in config.ZOOM_LANDMARKS}
    fires = False
    for key, (_, full) in exhaustive.items():
        if full is None:
            continue
        fine = cascade[key][1]
        if full >= thresholds[key[0]]:
            fires = True
            # A firing scale is never skipped, and its ROI keeps the true peak.
            assert fine == pytest.approx(full, abs=1e-4), key
        elif fine is not None:
            assert fine <= full + 1e-4, key
    assert oversized_landmark(image, profile, army_top) is fires
    assert fires is name.startswith("bases_zoomed")


def _landmark_workers():
    return [t for t in threading.enumerate() if t.name.startswith("zoom-landmark")]


def test_landmark_pool_is_persistent_and_bounded():
    image, profile, army_top = _reduced("bases/base_001.png")
    oversized_landmark(image, profile, army_top)
    others = threading.active_count() - len(_landmark_workers())
    for _ in range(5):
        assert not oversized_landmark(image, profile, army_top)
    workers = _landmark_workers()
    assert threading.active_count() - len(workers) == others
    assert 0 < len(workers) <= config.ZOOM_MATCH_WORKERS
