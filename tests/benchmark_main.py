"""Offline PC replay timings: python -m tests.benchmark_main.

These seconds exclude phone/ADB and live API latency. Vision cold initialization
is measured separately from warmed pipeline cycles.
"""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch
from uuid import uuid4

import main as app
from executor import Executor
from strategy import LLMStrategy
from tests.replay import DEFAULT_FIXTURE_DIR, ReplayDevice, fake_llm
from vision import Vision


STAGES = (
    "screenshot", "analyze_base", "detect_army", "plan_attack",
    "time_to_first_action", "total",
)


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def forbidden_factory(timeout_s):
    raise AssertionError("No live LLM permitted in offline benchmark")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=nonnegative_int, default=5,
                        help="number of distinct real base screenshots (default: 5)")
    parser.add_argument("--warmup", type=nonnegative_int, default=1,
                        help="unmeasured cycles before sampling (default: 1)")
    parser.add_argument("--out", type=Path,
                        help="new directory (default: unique debug_out/ subfolder)")
    args = parser.parse_args(argv)
    paths = sorted(DEFAULT_FIXTURE_DIR.glob("*.png"))
    if not 1 <= args.fixtures <= len(paths):
        parser.error(f"--fixtures must be between 1 and {len(paths)} real screenshots")
    paths = paths[:args.fixtures]
    output = args.out if args.out is not None else Path("debug_out") / (
        f"benchmark_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}_{uuid4().hex}"
    )
    # Refuse reuse even for explicit paths so previous runs remain intact.
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    vision = Vision()
    cold_init = time.perf_counter() - started
    planner = LLMStrategy(llm=fake_llm, total_timeout_s=3,
                          llm_factory=forbidden_factory)
    samples = {stage: [] for stage in STAGES}
    summaries = []
    with ExitStack() as stack:
        # Measure every selected base regardless of production loot policy.
        for name in ("MIN_GOLD", "MIN_ELIXIR", "MIN_DARK_ELIXIR"):
            stack.enter_context(patch.object(app.config, name, 0))
        for index in range(args.warmup + args.fixtures):
            warming = index < args.warmup
            sample_index = index if warming else index - args.warmup
            fixture = paths[sample_index % len(paths)]
            cycle_out = output / f"{'warmup' if warming else 'sample'}_{sample_index:03d}"
            device = ReplayDevice(fixture)
            result = app.run_once(device, vision, planner, Executor(cycle_out),
                                  dry_run=True, debug_out=cycle_out)
            summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
            if result.status != "completed" or result.exit_code:
                raise RuntimeError(f"Replay did not complete: {fixture}: {result.status}")
            if device.taps or device.swipes or summary["fallback_reason"]:
                raise RuntimeError(f"Replay must use dry-run and fake LLM: {fixture}")
            if not warming:
                summaries.append(str(result.summary_path.resolve()))
                for stage in STAGES:
                    value = summary["timing"][stage]
                    if value is None:
                        raise RuntimeError(f"Replay did not reach {stage}: {fixture}")
                    samples[stage].append(value)
    report = {
        "mode": "offline_pc_replay", "unit": "seconds",
        "fixtures": args.fixtures, "warmup": args.warmup,
        "output": str(output.resolve()), "vision_cold_init_s": cold_init,
        "timing": {
            stage: {"median": statistics.median(values),
                    "min": min(values), "max": max(values)}
            for stage, values in samples.items()
        },
        "summaries": summaries,
    }
    (output / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
