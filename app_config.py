"""Pipeline defaults; resource thresholds share executor's configuration."""

from executor.config import MIN_DARK_ELIXIR, MIN_ELIXIR, MIN_GOLD

DEBUG_OUT = "debug_out/"
RESULT_TIMEOUT_S = 240.0
RESULT_POLL_S = 1.0
LOOP_DELAY_S = 2.0
TIMING_STAGES = (
    "screen_size", "screenshot", "analyze_base", "loot", "detect_army",
    "plan_attack", "execute", "total",
)
