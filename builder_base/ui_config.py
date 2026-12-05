"""Constants and reference regions for language-independent Builder Base UI detection.

All reference coordinates use `core.contracts.REFERENCE_SIZE` (2400x1080) and
are mapped through `ScreenProfile` anchored to corners or screen centers so
aspect ratios (20:9, 16:9) and resolutions scale without stretching UI buttons.

`BB_UI_CALIBRATED` remains `False` until real Builder Base screenshots are
provided by the user and cropped via `builder_base.calibrate`.
"""

from __future__ import annotations

from pathlib import Path

from core.contracts import Corner

BB_PACKAGE_DIR = Path(__file__).resolve().parent
BB_TEMPLATE_DIR = BB_PACKAGE_DIR / "templates"
BB_UI_TEMPLATE_DIR = BB_TEMPLATE_DIR / "ui"
BB_BUILDING_TEMPLATE_DIR = BB_TEMPLATE_DIR / "buildings"
BB_ARMY_TEMPLATE_DIR = BB_TEMPLATE_DIR / "army"

BB_MANIFEST_NAME = "manifest.json"
BB_LABELS_NAME = "labels.json"

# Gate flag: set to True only after real Builder Base UI crops & offsets are verified.
BB_UI_CALIBRATED: bool = False

# Text-free UI icon template filenames (cropped from real BB screenshots when available).
BB_HOME_ATTACK_ICON = "bb_home_attack_icon.png"
BB_FIND_NOW_ICON = "bb_find_now_icon.png"
BB_RESULT_RETURN_ICON = "bb_result_return_icon.png"
BB_STAGE2_BANNER_ICON = "bb_stage2_banner_icon.png"

# Default normalized cross-correlation threshold for BB UI icons.
BB_UI_MATCH_THRESHOLD: float = 0.80

# Builder Base village screen: bottom-left yellow Attack ("Serang!") sword icon.
BB_HOME_CORNER = Corner.BOTTOM_LEFT
BB_HOME_SEARCH_REGION_REF: tuple[int, int, int, int] = (40, 800, 440, 1075)
BB_HOME_ACTION_OFFSET_REF: tuple[int, int] = (-5, 21)
BB_HOME_MATCH_THRESHOLD: float = BB_UI_MATCH_THRESHOLD

# Builder Base attack modal: bottom-right orange Find-Now ("Cari Sekarang!") button icon.
BB_FIND_NOW_CORNER = Corner.BOTTOM_RIGHT
BB_FIND_NOW_SEARCH_REGION_REF: tuple[int, int, int, int] = (1400, 700, 2360, 1070)
BB_FIND_NOW_ACTION_OFFSET_REF: tuple[int, int] = (0, 0)
BB_FIND_NOW_MATCH_THRESHOLD: float = BB_UI_MATCH_THRESHOLD

# Builder Base battle-result screen: bottom-center text-free icon mapped to Return button.
BB_RESULT_ANCHOR = "BOTTOM_CENTER"
BB_RESULT_SEARCH_REGION_REF: tuple[int, int, int, int] = (850, 760, 1750, 1080)
BB_RESULT_ACTION_OFFSET_REF: tuple[int, int] = (-281, 0)
BB_RESULT_MATCH_THRESHOLD: float = BB_UI_MATCH_THRESHOLD

# Builder Base Stage 2 ("Tahap 2") top-center text-free stage indicator icon.
BB_STAGE2_ANCHOR = "TOP_CENTER"
BB_STAGE2_SEARCH_REGION_REF: tuple[int, int, int, int] = (750, 0, 1650, 280)
BB_STAGE2_MATCH_THRESHOLD: float = BB_UI_MATCH_THRESHOLD

# Optional approved BB building template matching threshold.
BB_BUILDING_MATCH_THRESHOLD: float = 0.78

# Conservative HSV glow parameters on the BB army bar card border for hero/troop active ability.
BB_ABILITY_GLOW_HSV_LOW: tuple[int, int, int] = (20, 150, 210)
BB_ABILITY_GLOW_HSV_HIGH: tuple[int, int, int] = (45, 255, 255)
BB_ABILITY_GLOW_MIN_FRAC: float = 0.18
BB_ABILITY_BORDER_WIDTH_REF: int = 6
