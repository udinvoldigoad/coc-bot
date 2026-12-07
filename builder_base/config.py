"""Konstanta modul Builder Base (Desa Tukang).

Sumber data statis: APK Clash of Clans 19.32.4 (asset fingerprint 19.32.2), tabel
`characters.csv`, `heroes.csv`, `buildings.csv`, `special_abilities.csv`. Data hanya
DISALIN ke `builder_base/catalog.py` sebagai tabel Python; JSON/aset APK mentah tidak
pernah di-commit.
"""

from __future__ import annotations

# ---------- Provenance data ----------

# Tabel katalog BELUM diverifikasi di serangan live (HP). Ubah ke True setelah user konfirmasi.
BB_DATA_VERIFIED_LIVE = False
BB_SOURCE_APK_VERSION = "19.32.4"
BB_ASSET_FINGERPRINT = "19.32.2"

# ---------- LLM ----------

BB_LLM_MAX_ACTIONS = 18          # action dari LLM (sebelum ekspansi sebar); sisanya dipotong
BB_LLM_MAX_TOKENS = 900
BB_LLM_TEMPERATURE = 0.2
BB_LLM_TOTAL_TIMEOUT_S = 25.0    # total semua percobaan (deadline keras)
BB_LLM_MIN_ATTEMPT_S = 1.0       # sisa waktu di bawah ini: jangan coba lagi
BB_LLM_RETRIES_ON_INVALID = 1    # retry hanya kalau JSON rusak / tidak ada deploy valid
BB_REASONING_MAX_SENTENCES = 1
BB_MAX_T_MS = 180_000            # batas atas timestamp action LLM (3 menit per stage)
BB_MAX_HERO_SLOTS = 2            # Builder Base maksimal punya 1-2 slot hero

# ---------- Deploy tersebar ----------

BB_SPREAD_MAX_POINTS = 4         # maksimal titik per deploy troop (BB: army kecil)
BB_SPREAD_STEP_MS = 180          # jeda antartitik dalam satu deploy tersebar
BB_SINGLE_POINT_KINDS: frozenset[str] = frozenset({"hero"})

# ---------- Rule-based timeline ----------

BB_RULE_STEP_MS = 400            # jeda antarslot
BB_FAST_STEP_MS = 150            # jeda antarslot saat fast_deploy

# ---------- Ability ----------

# Troop ber-active-ability: re-tap slot setelah delay ini (kecuali override per unit di katalog).
BB_TROOP_ABILITY_DEFAULT_DELAY_MS = 2500
# Hero BB: ability pertama setelah hero di-deploy, lalu tiap recharge (3 level charge).
BB_HERO_FIRST_ABILITY_DELAY_MS = 4000
# APK: ActivationCooldown hero charge ability = 14000 ms; +1 dtk cadangan.
BB_HERO_ABILITY_RECHARGE_MS = 15000
# Cukup untuk seluruh durasi battle (~140 dtk); BBExecutor early-stop saat selesai & skip jika kartu mati.
BB_HERO_MAX_ABILITY_USES_PER_STAGE = 10

# ---------- Pro-player (T52) ----------

# Jeda minimal tap terakhir unit A -> tap pertama unit B (anti-interleave kartu troop).
BB_UNIT_SWITCH_GAP_MS = 120
BB_FAST_UNIT_SWITCH_GAP_MS = 80
# Sneaky Archer: count >= N dipecah 2 gelombang (rantai Cloak), jeda antargelombang.
BB_SNEAKY_STAGGER_MIN_COUNT = 4
BB_SNEAKY_WAVE_GAP_MS = 1400
# Cannon Cart turun sedikit di belakang tank (Mortar Mode lewat troop ability).
BB_CANNON_CART_TRAIL_MS = 600
# Two-side funnel: minimal slot troop ready berbeda supaya DPS diapit ke sisi tetangga.
BB_FUNNEL_MIN_TROOP_SLOTS = 3
# Skor sisi (makin kecil makin bagus): threat katalog, kedekatan defense kunci, jarak ke BH.
BB_PRO_THREAT_WEIGHT = 10.0
BB_PRO_AVOID_WEIGHT = 4.0
BB_PRO_CORE_WEIGHT = 1.0
BB_PRO_AVOID_GROUND: dict[str, float] = {"crusher": 1.0, "roaster": 0.7}
BB_PRO_AVOID_AIR: dict[str, float] = {"air_bombs": 1.0, "firecrackers": 0.8}
BB_MEMORY_MAX_CHARS = 700

# ---------- Stage & loop ----------

BB_MAX_STAGE = 2                 # BH6+: stage 2 (survivor + reinforcement)
BB_STAGE_WAIT_TIMEOUT_S = 180.0

# ---------- Real BB 2.0 army bar and cave (2400x1080 reference) ----------
BB_BAR_Y = (865, 882)
BB_BAR_MIN_JUMP = 40.0
BB_BAR_MIN_EDGE = 0.70
BB_BAR_MAX_STD = 45.0
BB_CARD_TOP_BOTTOM = (882, 1066)
BB_CARD_WIDTH = 132
BB_CARD_HERO_X = 374
BB_CARD_CAMP_X = 545
BB_CARD_CAMP_STEP = 152
BB_CARD_MAX_CAMPS = 9
BB_CARD_MIN_VALUE = 95
BB_CARD_ART_RECT = (15, 940, 117, 1040)
BB_CARD_COUNT_Y = (880, 926)
BB_CARD_BADGE_WHITE_HSV = (65, 190)
BB_CARD_BADGE_MIN_FRACTION = 0.04
BB_CARD_HEADER_MIN_FRACTION = 0.18
BB_CARD_COUNT_LEFT_FRACTION = 0.40
BB_CARD_BADGE_WIDTH_FRACTION = 0.36
BB_CAVE_SCENE_MIN_FRACTION = 0.50
BB_CAVE_SCENE_RECT = (0.20, 0.15, 0.80, 0.70)
BB_CAVE_SCENE_HUE = (95, 140)
BB_CAVE_SCENE_MAX_VALUE = 170
BB_CAVE_CENTER = (1210, 420)
BB_CAVE_CLIFF_RADII = (905, 652)
BB_CAVE_OUTER_RADII = (880, 634)
BB_MAX_ZOOM_CENTER = (1212, 480)
BB_MAX_ZOOM_CLIFF_RADII = (775, 560)
BB_MAX_ZOOM_OUTER_RADII = (745, 538)
BB_CAVE_SAMPLES_PER_SIDE = 24
BB_CAVE_FLANK_SATURATION = 135
BB_CAVE_FLANK_MIN_FRACTION = 0.30
BB_CAVE_FLANK_HALF_SIZE = (25, 40)
BB_CAVE_FLANK_HUE = (95, 120)
BB_CAVE_INNER_FLANK_RECTS = ((365, 460, 430, 510), (1980, 460, 2045, 510))
BB_CAVE_INNER_FLANK_MIN_FRACTION = 0.55
# Default green pine-forest Builder Base scenery (Stage 1 surface village).
# Check near the actual left/right screen flanks so camera pan after zoom_out never
# shifts a corner building or grass edge into the flank check box.
BB_FOREST_FAR_FLANK_RECTS = ((80, 400, 240, 620), (2160, 400, 2320, 620))
BB_FOREST_MID_FLANK_RECTS = ((330, 420, 420, 540), (1990, 420, 2080, 540))
BB_FOREST_TREE_HUE = (48, 88)
BB_FOREST_TREE_SAT = (65, 165)
BB_FOREST_TREE_MAX_VALUE = 85
BB_FOREST_MIN_FRACTION = 0.45
BB_FOREST_MAX_MEDIAN_VALUE = 78.0
BB_FOREST_MIN_VALUE_STD = 10.0
BB_FOREST_SCAN_Y = (445, 515)
BB_FOREST_GRASS_MIN_VALUE = 82
BB_FOREST_GRASS_MAX_SAT = 115
BB_FOREST_RX_BOUNDS = (730, 915)
BB_FOREST_OUTER_INSET = 30
BB_ISOMETRIC_Y_RATIO = 0.722
BB_CAVE_INNER_MARGIN = 0.94
BB_CAVE_STRUCTURE_MARGIN = 0.62
BB_CAVE_STRUCTURE_HSV = (45, 80, 95)  # max hue, min saturation/value
BB_CAVE_STRUCTURE_MIN_DETAIL = 12
BB_CAVE_RED_MIN_PIXELS = 100
BB_CAVE_RED_PADDING = 12
BB_CAVE_RED_HSV_MIN = (145, 25, 35)
BB_FOREST_RED_LOW_HUE_MAX = 14
BB_FOREST_RED_HIGH_HUE_MIN = 170
BB_FOREST_RED_MIN_SAT = 110
BB_FOREST_RED_MIN_VAL = 75
BB_CAVE_RED_LINE_MIN_LENGTH = 55
BB_CAVE_RED_LINE_MAX_GAP = 18
BB_CAVE_RED_LINE_THRESHOLD = 35
BB_CAVE_RED_LINE_SLOPES = (0.50, 0.95)
BB_CAVE_RED_SUPPORT_WIDTH = 6
BB_CAVE_RED_SPAWN_CLEARANCE = 22
BB_CAVE_SAMPLE_RANGE = (0.04, 0.96)
BB_CAVE_BOTTOM_LEFT_EXCLUSION = (980, 670)
BB_CAVE_BOTTOM_RIGHT_EXCLUSION = (1950, 720)
BB_CAVE_HUD_TOP = 105
BB_CAVE_ARMY_TOP = 855

# Dynamic 2D floor fit and per-tap terrain verification (reference pixels).
BB_FLOOR_HUE = (68, 95)
BB_FLOOR_SCAN_Y = (220, 670, 10)
BB_FLOOR_CENTER_Y = (300, 661, 4)
BB_FLOOR_MIN_ROWS = 12
BB_FLOOR_MAX_ERROR = 45
BB_CAVE_FIT_RX = (720, 1080)
BB_FOREST_FIT_RX = (720, 980)
BB_FLOOR_CLOSE = 22
BB_FLOOR_PATCH_SIZE = 14
BB_FLOOR_SPAWN_INSET = -40
BB_FLOOR_SPAWN_MIN_RADIUS = .72
BB_FLOOR_RADIAL_STEP = 10
BB_RED_EXCLUSION_RADIUS = 16
BB_MIN_SAFE_SPAWNS = 12
BB_BUILDING_SCALE_FACTORS = (.82, .88, .94, 1.00, 1.06, 1.12, 1.18, 1.24, 1.30)
BB_BUILDING_COARSE_SCALE = .2
BB_BUILDING_COARSE_TOLERANCE = .18
BB_BUILDING_COARSE_PEAKS = 4
BB_BUILDING_REFINE_PAD = 6
BB_FLOOR_BLUE_HUE = (95, 122)
BB_FLOOR_BLUE_MIN_SAT = 138
BB_FLOOR_SMOOTH_SIZE = (42, 22)
BB_FLOOR_SCAN_X = (160, 1200, 2240)
BB_FLOOR_VIEW_TOP = 95
BB_FLOOR_CLIFF_FRACTION = .45
BB_FLOOR_CAVE_MAX_BLUE = .25
BB_FLOOR_FOREST_MIN_GRASS = .70
BB_FLOOR_FIT_PERCENTILE = 60
BB_FLOOR_CAVE_PATCH_MAX = .10
BB_FLOOR_FOREST_PATCH_MAX = .20
BB_MIN_SAFE_SIDES = 2
BB_CAVE_VEGETATION_HSV_LOW = (48, 65, 0)
BB_CAVE_VEGETATION_HSV_HIGH = (88, 255, 170)
