import os

DEBUG_OUT = "debug_out"
OVERLAY_FILENAME = "battle_plan_overlay.png"
TAP_MARKER_RADIUS = 12
SLOT_SELECT_DELAY_MS = 80
REPEAT_TAP_DELAY_MS = 60


def _env_int(name: str, default: int, min_val: int = 0) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    return parsed if parsed >= min_val else default


MIN_GOLD = _env_int("COCBOT_MIN_GOLD", 150_000, 0)
MIN_ELIXIR = _env_int("COCBOT_MIN_ELIXIR", 150_000, 0)
MIN_DARK_ELIXIR = _env_int("COCBOT_MIN_DARK_ELIXIR", 0, 0)
MAX_SKIPS = _env_int("COCBOT_MAX_SKIPS", 30, 1)
# Center of the orange Next button in tests/fixtures/bases/base_001.png.
NEXT_BUTTON_REF = (2140, 775)
NEXT_DELAY_S = 2.0

# Safe UI navigation limits and transition delays.
NAV_MAX_STEPS = 8
NAV_STEP_DELAY_S = 1.5
NAV_SCOUTING_SETTLE_S = 1.0
NAV_POLL_S = 1.0
NAV_MAX_UNKNOWN_POLLS = 15
NAV_RETURN_HOME_TIMEOUT_S = 15.0
