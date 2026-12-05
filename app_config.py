"""Pipeline defaults; resource thresholds share executor's configuration."""

from pathlib import Path

from executor.config import MAX_SKIPS, MIN_DARK_ELIXIR, MIN_ELIXIR, MIN_GOLD

DEBUG_OUT = "debug_out/"
RAW_SUBDIR = "raw"
RAW_PNG_COMPRESSION = 1
RESULT_TIMEOUT_S = 240.0
RESULT_POLL_S = 1.0
LOOP_DELAY_S = 2.0
LIVE_WAIT_FIXED_S = 185
# --live only: automatic device.zoom_out() attempts while base.zoom_ok is False.
# Dry-run never calls zoom_out (no touch gesture).
MAX_ZOOM_OUT_RETRIES = 2
# Absolute destination, independent of the shell's working directory.
RESULTS_FIXTURE_DIR = Path(__file__).resolve().parent / "tests" / "fixtures" / "results"
# New runs keep screen_size null: size comes from the screenshot. Reports retain
# positive historical measurements from before T8 and ignore zero/null values.
TIMING_STAGES = (
    "screen_size", "screenshot", "analyze_base", "detect_army", "loot",
    "plan_attack", "time_to_first_action", "execute", "raw_write", "total",
)
# Cycle JSON records timing_version; JSON without it predates T23 (loot ran
# before detect_army, and early stops left zero placeholders).
TIMING_VERSION = 2
# Execution order used to exclude unrun stages from stopped cycles.
TIMING_PIPELINE_STAGES = (
    "screenshot", "analyze_base", "detect_army", "loot", "plan_attack",
    "time_to_first_action", "execute",
)
TIMING_LEGACY_PIPELINE_STAGES = (
    "screenshot", "analyze_base", "loot", "detect_army", "plan_attack",
    "time_to_first_action", "execute",
)
TIMING_STOP_AFTER = {
    "skipped": "loot", "not_scouting": "detect_army", "zoom_required": "analyze_base",
    "portrait": "screenshot", "detector_unavailable": None,
    "dry_run_nav": None, "nav_timeout": None, "nav_detector_unavailable": None,
    "interrupted": None, "error": None,
}
