"""Vision paths and tunable thresholds (reference coordinates: 2400x1080)."""

from pathlib import Path

from core.contracts import Corner

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = PACKAGE_DIR / "templates"
FIXTURE_DIR = PACKAGE_DIR.parent / "tests" / "fixtures"
DEBUG_DIR = PACKAGE_DIR / "debug_out"
MANIFEST_NAME = "manifest.json"
CROP_WINDOW_SIZE = (1600, 900)
CATEGORIES = (
    "troop", "spell", "hero", "siege", "clan_castle",
    "loot_digit", "count_digit", "town_hall", "defense", "button",
)
MATCH_THRESHOLD = 0.86
DIGIT_THRESHOLD = 0.88
NMS_IOU = 0.30
MAX_MATCHES_PER_TEMPLATE = 100
ARMY_TOP = 890
ARMY_BOTTOM = 1075
ARMY_ICON_SEARCH_TOP = 920
ARMY_ICON_SEARCH_BOTTOM = 1045
ARMY_LEFT = 100
ARMY_RIGHT_MARGIN = 100
ARMY_COUNT_HEIGHT = 43
ARMY_SLOT_WIDTH = 132
ARMY_SLOT_HEIGHT = 170
READY_SATURATION = 45
# Cloud fade lowers the median, but active artwork retains a colorful quartile.
READY_SATURATION_P75 = 60
LOOT_REGIONS = {
    "gold": (188, 132, 450, 175),
    "elixir": (188, 192, 450, 237),
    "dark_elixir": (188, 253, 450, 296),
}
LOOT_AUDIT_DIR = DEBUG_DIR / "loot_audit"
LOOT_AUDIT_PANEL = (135, 120, 460, 305)
LOOT_AUDIT_ROUNDS = 3
DEPLOY_HSV_LOW = (0, 110, 65)
DEPLOY_HSV_HIGH = (14, 255, 230)
DEPLOY_LINE_MIN_LENGTH = 75
DEPLOY_LINE_MAX_GAP = 30
DEPLOY_SLOPE_RANGE = (0.42, 0.95)
DEPLOY_EDGE_MARGIN = 25
SPAWN_DISTANCE = 48
SPAWN_SPACING = 150
# Spawn geometry uses local red contrast, independently of the calibrated HSV
# camera test. All lengths below are reference pixels, scaled by ScreenProfile.
BOUNDARY_RED_BLUR = 15
BOUNDARY_RED_CONTRAST = 4
BOUNDARY_RED_RIDGE = 3
BOUNDARY_RED_RIDGE_OFFSET = (3, 4)
BOUNDARY_RED_BLUE_MARGIN = 18
BOUNDARY_RED_MIN_VALUE = 65
BOUNDARY_ISOMETRIC_SLOPE = 0.75
BOUNDARY_OUTWARD_MIN = 480
BOUNDARY_OUTWARD_MAX = 760
BOUNDARY_OUTER_CLUSTER = 28
BOUNDARY_OUTER_SUPPORT = 150
BOUNDARY_OUTER_MIN_SPAN = 120
BOUNDARY_LINE_COVERAGE = 0.82
BOUNDARY_LINE_SLOPE_TOLERANCE = 0.12
BOUNDARY_SIDE_TOP_LIMIT = 0.72
BOUNDARY_SIDE_BOTTOM_LIMIT = 0.35
# Approved maximum-zoom fallback: the middle of the outer 44x44 deployment
# strip, beyond the 40x40 building area. Used only without supported red runs.
BOUNDARY_FALLBACK_OUTWARD = 690
BOUNDARY_GROUND_PATCH_RADIUS = 20
BOUNDARY_GROUND_MAX_STD = 30
MIN_BOUNDARY_LINES = 4
CARD_CANNY = (60, 160)
CARD_WIDTH_RANGE = (0.65, 1.15)
CARD_HEIGHT_RANGE = (0.70, 1.15)
DIGIT_WHITE_VALUE = 190
DIGIT_WHITE_SATURATION = 85
DIGIT_MIN_HEIGHT = 12
DIGIT_MIN_AREA = 8
DIGIT_COVERAGE = 0.90
DIGIT_HEIGHT_FRACTION = 0.75
# Digit crops include two padded sides plus the dark glyph outline.
DIGIT_PADDING = 2
DIGIT_MAX_OVERLAP = 2 * DIGIT_PADDING + 1
DIGIT_ROW_CENTER_TOLERANCE = 0.20
DIGIT_MAX_HEIGHT_FRACTION = 1.25
DIGIT_OUTLINE_RADIUS = 3
DIGIT_OUTLINE_VALUE = 100
DIGIT_OUTLINE_MIN_COVERAGE = 0.35
BOUNDARY_HOUGH_THRESHOLD = 35
BOUNDARY_MORPH_SIZE = 3
BOUNDARY_MIN_SUPPORT = 250
BOUNDARY_FIT_INTERCEPT_TOLERANCE = 65
BOUNDARY_FIT_SLOPE_TOLERANCE = 0.10
# Maximum-zoom fixture calibration, in reference UI pixels. The red boundary
# is jagged, so extrapolating its upper runs does not recover a literal vertex.
# Lowest fitted top across the 52 originals: -224.22px; allow 240px uncertainty.
ZOOM_TOP_EXTRAPOLATION_ALLOWANCE = 240
# At the reference mid-height the smallest measured lateral margin is 180.65px.
# Keep a 150px clearance; larger camera footprints must still be rejected.
ZOOM_SIDE_CLEARANCE = 150
# Camera magnification is separate from device/UI calibration in ScreenProfile.
# Oversized world icons veto misleading fits to internal roofs/walls.
ZOOM_CAMERA_MAGNIFICATIONS = (1.5, 2.0, 2.5, 3.0)
ZOOM_MATCH_DOWNSAMPLE = 0.5
ZOOM_LANDMARKS = (
    (TEMPLATE_DIR / "zoom" / "gold_storage.png", 0.65),
    (TEMPLATE_DIR / "zoom" / "mortar_barrel.png", 0.85),
)
# Coarse-to-fine landmark veto. Every (landmark, scale) is first matched on the
# match view shrunk by ZOOM_COARSE_FACTOR; only coarse peaks scoring at least
# threshold - ZOOM_COARSE_GATE_OFFSET are re-scored at full match resolution
# (small ROI around the peaks), and only that fine score is compared with the
# threshold. Fixture calibration (63 frames incl. 1200x540): lowest coarse
# score of a firing scale 0.599 (gold, gate 0.50) / 0.850 (mortar, gate 0.70).
ZOOM_COARSE_FACTOR = 0.5
ZOOM_COARSE_GATE_OFFSET = 0.15
# Coarse templates smaller than this (px) are matched at full resolution only.
ZOOM_COARSE_MIN_TEMPLATE = 6
# Fine ROI padding around a coarse peak, in coarse pixels.
ZOOM_COARSE_ROI_PAD = 3
# Too many separate coarse peaks: one full fine match is cheaper than many ROIs.
ZOOM_COARSE_MAX_ROIS = 6
# One persistent module-level pool (lazy, bounded); OpenCV releases the GIL.
ZOOM_MATCH_WORKERS = 8
COMPLETE_BOUNDARY_AREA_FRACTION = 0.60
BOUNDARY_UI_MASKS = ((0, 0, 460, 330), (1850, 0, 2400, 260),
                     (0, 760, 1000, 890), (1960, 690, 2400, 890))
OVERLAY_COLOR = (50, 240, 255)
OVERLAY_SPAWN_COLOR = (0, 255, 0)

# Offline preparation only; production Vision never calls an LLM.
LLM_ENV_PATH = Path(r"D:\Poject-2026\Clash-of-Clans-AutoPilot\.env")
LLM_TIMEOUT = 45
LLM_MAX_TOKENS = 600
LLM_RETRIES = 2
LLM_CACHE_DIR = DEBUG_DIR / "llm_cache"
LABELS_NAME = "labels.json"
ARMY_TEMPLATE_SUBDIR = "army"
DIGIT_TEMPLATE_SUBDIR = "digits"
AUTO_SLOT_LEFTS = (425, 563, 701, 855, 993, 1149, 1287, 1425, 1563, 1701, 1839)
AUTO_SLOT_WIDTH = 128
AUTO_SLOT_TOP = 899
AUTO_SLOT_BOTTOM = 1067
AUTO_ICON_TOP = 940
AUTO_ICON_BOTTOM = 1016
AUTO_ICON_INSET = 7
AUTO_HEADER_TOP = 903
AUTO_HEADER_BOTTOM = 932
AUTO_HEADER_HSV_LOW = (85, 65, 80)
AUTO_HEADER_HSV_HIGH = (165, 255, 255)
AUTO_HEADER_MIN_COVERAGE = 0.20
CLUSTER_SIZE = (64, 48)
CLUSTER_SSIM_THRESHOLD = 0.82
CLUSTER_HIST_THRESHOLD = 0.85
DIGIT_MAX_ASPECT = 1.4
DIGIT_EXTRACTION_MIN_HEIGHT = 17
COUNT_DIGIT_HEIGHT_FRACTION = 0.90
REVIEW_COLUMNS = 5
REVIEW_CELL_SIZE = (240, 185)
REVIEW_HEADER_HEIGHT = 95

# Offline building discovery: all dimensions are reference pixels.
BUILDING_TEMPLATE_SUBDIR = "buildings"
BUILDING_REVIEW_PNG_COMPRESSION = 9
BUILDING_TILE_GRID_RADIUS = 2
BUILDING_TILE_GRID_STEP = 32
BUILDING_TILE_CELL_SIZE = (210, 260)
BUILDING_GRID_SIZE = 100
BUILDING_FINE_GRID_SIZE = 10
BUILDING_CONTEXT_SIZE = 180
BUILDING_CROP_SIZE = {"AirDefense": (46, 58), "TownHall": (94, 108)}
BUILDING_MATCH_THRESHOLD = 0.78
BUILDING_MIN_CENTER_DISTANCE = 42
BUILDING_SEARCH_RADIUS = (850, 600)
BUILDING_MATCH_DOWNSAMPLE = 0.5
BUILDING_COARSE_FACTOR = 0.5
BUILDING_COARSE_GATE_OFFSET = 0.14
BUILDING_COARSE_MIN_TEMPLATE = 8
BUILDING_MATCH_WORKERS = 12
BUILDING_SCALE_CACHE_SIZE = 32
BUILDING_TRUTH_NAME = "buildings_truth.json"
BUILDING_EVAL_CENTER_TOLERANCE = 30
BUILDING_BENCHMARK_ROUNDS = 3
BUILDING_BENCHMARK_SAMPLES = 5
BUILDING_DIAMOND_MARGIN = 1.15
BUILDING_UI_MASKS = BOUNDARY_UI_MASKS + ((950, 0, 1450, 120),)
# Mirrored from strategy/config.py HUD_MASK_REF; avoid importing another owner.
BUILDING_HUD_MASKS = (
    ((900, 0, 1500, 120), 'TOP_CENTER'),
    ((0, 0, 580, 315), Corner.TOP_LEFT),
    ((1850, 0, 2400, 255), Corner.TOP_RIGHT),
    ((100, 765, 1010, 875), Corner.BOTTOM_LEFT),
    ((1960, 690, 2400, 870), Corner.BOTTOM_RIGHT),
    ((0, 875, 2400, 1080), 'BOTTOM_FULL'),
)

# Result-screen detection supports two text-free paths (see vision/templates/result/README.md):
# 1) Legacy bottom-center right-hand gray icon button (`return_home_icon.png`).
# 2) Top-center left golden ribbon tail (`result_ribbon_left.png`) paired with
#    bottom-center green Return-Home button color + shape verification, covering
#    battle-result screens that omit the right-hand gray icon button.
RESULT_TEMPLATE_DIR = TEMPLATE_DIR / "result"
RESULT_ICON_TEMPLATE = "return_home_icon.png"
RESULT_RIBBON_TEMPLATE = "result_ribbon_left.png"
RESULT_MATCH_THRESHOLD = 0.80
RESULT_RIBBON_MATCH_THRESHOLD = 0.80
# Reference bounds (x0, y0, x1, y1) around the text-free gray icon button
# (ref center ~(1481, 932)). Anchored bottom-center like the army bar: x is measured
# from the screen center, y from the bottom edge (vision.tools.auto_army.bottom_center).
RESULT_SEARCH_REGION_REF = (1250, 780, 1720, 1080)
# Reference bounds around the text-free left golden ribbon tail (crop [235:355, 760:895]),
# anchored TOP_CENTER so x is measured from the safe-area horizontal center and y from top.
RESULT_RIBBON_ANCHOR = "TOP_CENTER"
RESULT_RIBBON_SEARCH_REGION_REF = (680, 180, 960, 410)
# Bottom-center interior bounds and green HSV/shape thresholds for the
# Return-Home ("Ke Beranda") button (~(1200, 932) at 2400x1080). The value
# floor retains the colored button at 0.55x screen brightness.
RESULT_GREEN_BTN_REGION_REF = (1080, 882, 1320, 982)
RESULT_GREEN_BTN_HSV_LOW = (35, 110, 70)
RESULT_GREEN_BTN_HSV_HIGH = (65, 255, 255)
RESULT_GREEN_BTN_MIN_FRACTION = 0.55
RESULT_GREEN_BTN_MIN_SPAN_FRACTION = 0.75

# Layer 2 flexible army-bar detection (reference coordinates: 2400x1080).
FLEX_MIN_DIGIT_LABELS = 5
FLEX_BAR_TOP = 880
FLEX_BAR_BOTTOM = 898
FLEX_BAR_LINE_JUMP = 25.0
FLEX_BAR_COL_EDGE_DIFF = 12.0
FLEX_BAR_COL_EDGE_FRAC = 0.70
FLEX_BAR_ROW_MAX_STD = 32.0
FLEX_BAR_BG_STRIP_HEIGHT = 6
FLEX_CARD_SEARCH_LEFT = 100
FLEX_CARD_SEARCH_RIGHT = 2300
FLEX_CARD_TOP = 899
FLEX_CARD_BOTTOM = 1067
FLEX_CARD_WIDTH = 126
FLEX_CARD_BAND_TOP = 895
FLEX_CARD_BAND_BOTTOM = 1074
FLEX_CARD_INNER_Y = (17, 159)
FLEX_CARD_BOTTOM_BORDER_Y = (165, 177)
FLEX_CARD_EDGE_DIFF = 35.0
FLEX_CARD_EDGE_BRIGHT = 130.0
FLEX_CARD_MIN_EDGE = 0.45
FLEX_CARD_MIN_BRIGHT_VALUE = 125.0
FLEX_CARD_BG_VALUE_OFFSET = 35.0
FLEX_CARD_MIN_INNER_BRIGHT = 0.55
FLEX_CARD_BOTTOM_DARK_VALUE = 35.0
FLEX_CARD_MIN_BOTTOM_DARK = 0.55
FLEX_CARD_HAZE_BOTTOM_VALUE = 125.0
FLEX_CARD_HAZE_MIN_EDGE = 0.85
FLEX_CARD_HAZE_MIN_INNER_BRIGHT = 0.85
FLEX_CARD_NMS_OVERLAP = 0.15
FLEX_L1_HORIZONTAL_OVERLAP = 0.35
FLEX_TROOP_HDR_HSV = ((95, 60, 70), (118, 255, 255))
FLEX_SPELL_HDR_HSV = ((119, 50, 60), (168, 255, 255))
FLEX_HDR_COLOR_MIN = 0.30
FLEX_CC_CYAN_HSV = ((84, 100, 150), (104, 255, 255))
FLEX_CC_SWAP_GREEN_HSV = ((35, 80, 120), (78, 255, 255))
FLEX_CC_CYAN_MIN = 0.35
FLEX_CC_COMBO_CYAN_MIN = 0.18
FLEX_CC_COMBO_GREEN_MIN = 0.15
FLEX_CC_LOWER_CYAN_MIN = 0.50
FLEX_CC_MAX_SPELL_HDR = 0.25
FLEX_COUNT_GLYPH_WHITE_S = 80
FLEX_COUNT_GLYPH_WHITE_V = 200
FLEX_COUNT_GLYPH_DARK_V = 80
FLEX_COUNT_GLYPH_WHITE_MIN = 0.08
FLEX_COUNT_GLYPH_DARK_MIN = 0.06
