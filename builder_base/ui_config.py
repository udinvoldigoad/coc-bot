"""Constants and reference regions for language-independent Builder Base UI detection.

All reference coordinates use `core.contracts.REFERENCE_SIZE` (2400x1080) and
are mapped through `ScreenProfile` anchored to corners or screen centers so
aspect ratios (20:9, 16:9) and resolutions scale without stretching UI buttons.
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

# Gate flag: True after real Builder Base UI crops, anchors, and Stage 2 structural rules are verified.
BB_UI_CALIBRATED: bool = True

# Reserved gate for mid-battle hero/troop active-ability border glow calibration (T50).
BB_ABILITY_CALIBRATED: bool = False

# Text-free UI icon template filenames (normalized to 2400x1080 reference scale).
BB_HOME_ATTACK_ICON = "bb_home_attack_icon.png"
BB_FIND_NOW_ICON = "bb_find_now_icon.png"
BB_RESULT_RETURN_ICON = "bb_result_return_icon.png"
BB_STAGE2_BANNER_ICON = "bb_stage2_banner_icon.png"

# Default normalized cross-correlation threshold for BB UI icons.
BB_UI_MATCH_THRESHOLD: float = 0.80

# 1) Builder Base village screen (`bb_home`):
#    Bottom-left yellow Attack ("Tempur") crossed-axes icon above the text label.
#    Icon crop @2400x1080: rect=(145, 888, 144, 106), center=(217, 941) -> yellow button center=(217, 965).
BB_HOME_CORNER = Corner.BOTTOM_LEFT
BB_HOME_SEARCH_REGION_REF: tuple[int, int, int, int] = (80, 820, 420, 1075)
BB_HOME_ACTION_OFFSET_REF: tuple[int, int] = (0, 24)
BB_HOME_MATCH_THRESHOLD: float = BB_UI_MATCH_THRESHOLD

# 2) Builder Base attack modal (`bb_attack_menu`):
#    Top-left silver crossed battle axes on the centered "Mulai Serangan" modal header.
#    Anchored TOP_CENTER so the centered modal maps cleanly across 20:9 and 16:9 without stretching.
#    Icon crop @2400x1080: rect=(565, 148, 140, 120), center=(635, 208) -> green "Cari Sekarang!" center=(1664, 711).
BB_FIND_NOW_ANCHOR = "TOP_CENTER"
BB_FIND_NOW_SEARCH_REGION_REF: tuple[int, int, int, int] = (460, 80, 820, 320)
BB_FIND_NOW_ACTION_OFFSET_REF: tuple[int, int] = (1029, 503)
BB_FIND_NOW_MATCH_THRESHOLD: float = BB_UI_MATCH_THRESHOLD

# 3) Builder Base battle-result screen (`bb_result`):
#    Battle Machine riveted wooden barrel torso at left of result artwork (TOP_CENTER),
#    paired with dim-safe HSV+shape verification of the bottom-center green Return-Home button.
BB_RESULT_ANCHOR = "TOP_CENTER"
BB_RESULT_SEARCH_REGION_REF: tuple[int, int, int, int] = (420, 280, 780, 620)
BB_RESULT_LEGACY_SEARCH_REGION_REF: tuple[int, int, int, int] = (850, 760, 1750, 1080)
BB_RESULT_ACTION_TARGET_REF: tuple[int, int] = (1200, 914)
BB_RESULT_ACTION_OFFSET_REF: tuple[int, int] = (610, 466)
BB_RESULT_MATCH_THRESHOLD: float = BB_UI_MATCH_THRESHOLD

# Bottom-center green Return-Home ("Ke Beranda") button verification (survives 0.55x-0.65x dimming).
BB_RESULT_GREEN_BTN_REGION_REF: tuple[int, int, int, int] = (1060, 855, 1340, 975)
BB_RESULT_GREEN_BTN_HSV_LOW: tuple[int, int, int] = (35, 80, 70)
BB_RESULT_GREEN_BTN_HSV_HIGH: tuple[int, int, int] = (80, 255, 255)
BB_RESULT_GREEN_BTN_MIN_FRAC: float = 0.35
BB_RESULT_GREEN_BTN_MIN_WIDTH_FRAC: float = 0.65
BB_RESULT_GREEN_BTN_MIN_HEIGHT_FRAC: float = 0.50

# 4) Builder Base Stage 2 scouting (`bb_stage_2_scouting`) & Mid-Battle disambiguation:
#    Optional top-center template region plus calibrated language-free structural HUD geometry.
BB_STAGE2_ANCHOR = "TOP_CENTER"
BB_STAGE2_SEARCH_REGION_REF: tuple[int, int, int, int] = (750, 0, 1650, 280)
BB_STAGE2_MATCH_THRESHOLD: float = BB_UI_MATCH_THRESHOLD

# Bottom-left red Surrender ("Menyerah") / End-Battle ("Akhiri Serangan") pill button.
BB_BATTLE_RED_BTN_CORNER = Corner.BOTTOM_LEFT
BB_BATTLE_RED_BTN_REGION_REF: tuple[int, int, int, int] = (115, 708, 345, 792)
BB_BATTLE_RED_HUE_LOW_MAX: int = 10
BB_BATTLE_RED_HUE_HIGH_MIN: int = 168
BB_BATTLE_RED_MIN_SAT: int = 110
BB_BATTLE_RED_MIN_VAL: int = 70
BB_BATTLE_RED_DOMINANCE: int = 30
BB_BATTLE_RED_MIN_FRAC: float = 0.18
BB_BATTLE_RED_MIN_WIDTH_FRAC: float = 0.55

# Bottom-right mid-battle damage panel ("Total Kerusakan XX%") dark box + bright white percentage text.
BB_DAMAGE_PANEL_CORNER = Corner.BOTTOM_RIGHT
BB_DAMAGE_PANEL_REGION_REF: tuple[int, int, int, int] = (1975, 735, 2305, 855)
BB_DAMAGE_WHITE_MAX_SAT: int = 60
BB_DAMAGE_WHITE_MIN_VAL: int = 190
BB_DAMAGE_DARK_MAX_VAL: int = 75
BB_DAMAGE_DARK_MIN_FRAC: float = 0.25
BB_MID_BATTLE_WHITE_MIN_FRAC: float = 0.025
BB_STAGE2_MAX_DAMAGE_WHITE_FRAC: float = 0.020

# Bottom-right Home Village orange Next ("Berikutnya") button veto.
BB_HV_NEXT_BTN_CORNER = Corner.BOTTOM_RIGHT
BB_HV_NEXT_BTN_REGION_REF: tuple[int, int, int, int] = (1980, 700, 2310, 855)
BB_HV_NEXT_HSV_LOW: tuple[int, int, int] = (8, 140, 150)
BB_HV_NEXT_HSV_HIGH: tuple[int, int, int] = (26, 255, 255)
BB_HV_NEXT_MAX_FRAC: float = 0.12

# Optional approved BB building template matching threshold.
BB_BUILDING_MATCH_THRESHOLD: float = 0.78

# Conservative HSV glow parameters on the BB army bar card border for hero/troop active ability.
BB_ABILITY_GLOW_HSV_LOW: tuple[int, int, int] = (20, 150, 210)
BB_ABILITY_GLOW_HSV_HIGH: tuple[int, int, int] = (45, 255, 255)
BB_ABILITY_GLOW_MIN_FRAC: float = 0.18
BB_ABILITY_BORDER_WIDTH_REF: int = 6
