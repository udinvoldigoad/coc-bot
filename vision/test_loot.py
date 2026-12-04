"""Loot regressions against real screenshots and reviewer-supplied truth."""

import json
from pathlib import Path

import cv2
import pytest

from core.contracts import Corner
from vision import Vision, config
from vision.tools.crop_templates import read_image


TRUTH = {
    "base_005": (439873, 353210, 1389),
    "base_006": (498011, 374926, 4539),
    "base_010": (1150502, 1150468, 6491),
}
BASELINE = json.loads(Path(__file__).with_name("loot_readability_baseline.json").read_text())["fixtures"]


@pytest.mark.parametrize("fixture,expected,scale",
                         [(fixture, expected, 1.0) for fixture, expected in TRUTH.items()]
                         + [(fixture, TRUTH[fixture], .75) for fixture in ("base_005", "base_006")])
def test_reviewer_loot_truth(fixture, expected, scale):
    vision = Vision()
    image = read_image(config.FIXTURE_DIR / "bases" / f"{fixture}.png")
    if scale != 1:
        image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    profile = vision._profile(image)
    actual = tuple(vision._number(image, profile, vision._region(profile, bounds, Corner.TOP_LEFT), "loot_digit")
                   for bounds in config.LOOT_REGIONS.values())
    assert actual == expected


def test_downscaled_missing_matches_remain_unknown():
    # At 75%, the approved matcher misses 5/9 in these two rows. The coverage
    # check must preserve None rather than returning the remaining digits.
    image = read_image(config.FIXTURE_DIR / "bases" / "base_010.png")
    image = cv2.resize(image, (1800, 810), interpolation=cv2.INTER_AREA)
    vision = Vision()
    profile = vision._profile(image)
    for name in ("elixir", "dark_elixir"):
        region = vision._region(profile, config.LOOT_REGIONS[name], Corner.TOP_LEFT)
        assert vision._number(image, profile, region, "loot_digit") is None


@pytest.mark.parametrize("fixture,expected", TRUTH.items())
@pytest.mark.parametrize("row", range(3), ids=list(config.LOOT_REGIONS))
def test_missing_approved_digit_fails_closed(fixture, expected, row):
    image = read_image(config.FIXTURE_DIR / "bases" / f"{fixture}.png")
    for missing in set(str(expected[row])):
        vision = Vision()
        # Remove all variants of one label without modifying approved assets.
        vision.matcher.templates = [template for template in vision.matcher.templates
                                    if not (template.category == "loot_digit" and template.label == missing)]
        profile = vision._profile(image)
        region = vision._region(profile, list(config.LOOT_REGIONS.values())[row], Corner.TOP_LEFT)
        assert vision._number(image, profile, region, "loot_digit") is None, (fixture, row, missing)


@pytest.mark.parametrize("fixture,previous", BASELINE.items())
def test_previously_readable_values_are_preserved(fixture, previous):
    # Compatibility with observed outputs, not a claim of visual correctness.
    vision = Vision()
    image = read_image(config.FIXTURE_DIR / "bases" / fixture)
    profile = vision._profile(image)
    for name, value in previous.items():
        region = vision._region(profile, config.LOOT_REGIONS[name], Corner.TOP_LEFT)
        assert vision._number(image, profile, region, "loot_digit") == value
