"""Pipeline defaults; resource thresholds share executor's configuration."""

from pathlib import Path

from executor.config import MIN_DARK_ELIXIR, MIN_ELIXIR, MIN_GOLD

DEBUG_OUT = "debug_out/"
RAW_SUBDIR = "raw"
RAW_PNG_COMPRESSION = 1
RESULT_TIMEOUT_S = 240.0
RESULT_POLL_S = 1.0
LOOP_DELAY_S = 2.0
LIVE_WAIT_FIXED_S = 185
# Absolute destination, independent of the shell's working directory.
RESULTS_FIXTURE_DIR = Path(__file__).resolve().parent / "tests" / "fixtures" / "results"
# Keep screen_size for JSON compatibility, but always null: size comes from the
# screenshot, without a separate device operation. Reports ignore old zeroes too.
TIMING_STAGES = (
    "screen_size", "screenshot", "analyze_base", "loot", "detect_army",
    "plan_attack", "time_to_first_action", "execute", "raw_write", "total",
)
# Execution order used to exclude unrun stages in historical zero-filled JSON.
TIMING_PIPELINE_STAGES = (
    "screenshot", "analyze_base", "loot", "detect_army", "plan_attack",
    "time_to_first_action", "execute",
)
TIMING_STOP_AFTER = {
    "skipped": "loot", "zoom_required": "analyze_base",
    "portrait": "screenshot", "detector_unavailable": None,
}
