"""End-to-end pipeline. Pipeline defaults are documented in app_config.py."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from uuid import uuid4

import app_config as config
from core.contracts import BattlePlan, Device, Executor, ScreenProfile, Strategy, Vision
from executor.loot_filter import loot_ok, skip_base
from executor.state_machine import BattleStateMachine, BotState, wait_for_result

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    status: str
    exit_code: int
    summary_path: Path
    plan: BattlePlan | None = None


@dataclass
class Pipeline:
    device: Device
    vision: Vision
    strategy: Strategy
    executor: Executor
    result_detector: object | None = None


def run_once(device, vision, strategy, executor, *, dry_run=True,
             debug_out=config.DEBUG_OUT, result_detector=None) -> RunResult:
    """Inspect one base and always write a report, including early stops.

    Rejected loot ends this cycle after one proposed/actual skip. The next
    loop cycle checks orientation and zoom again before considering a base.
    """
    started = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    output = Path(debug_out)
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / f"cycle_{uuid4().hex}.json"
    machine = BattleStateMachine(dry_run=dry_run)
    timings = dict.fromkeys(config.TIMING_STAGES, 0.0)
    result = RunResult("error", 1, summary_path)
    base = None
    error = None

    def timed(stage, operation):
        start = time.perf_counter()
        try:
            return operation()
        finally:
            timings[stage] = time.perf_counter() - start
            logger.info("stage=%s duration_s=%.4f", stage, timings[stage])

    try:
        width, height = timed("screen_size", device.screen_size)
        if height > width:
            print("Buka Clash of Clans dulu")
            result.status = "portrait"
            return result
        image = timed("screenshot", device.screenshot)
        base = timed("analyze_base", lambda: vision.analyze_base(image))
        if not base.zoom_ok:
            print("Silakan zoom out manual di game sebelum analisis ulang.")
            result.status = "zoom_required"
            return result

        def check_loot():
            if loot_ok(base.loot, config.MIN_GOLD, config.MIN_ELIXIR, config.MIN_DARK_ELIXIR):
                return True
            skip_base(device, ScreenProfile((width, height)), dry_run=dry_run)
            return False

        if not timed("loot", check_loot):
            result.status, result.exit_code = "skipped", 0
            return result
        army = timed("detect_army", lambda: vision.detect_army(image))
        result.plan = timed("plan_attack", lambda: strategy.plan_attack(base, army))
        machine.transition(BotState.ATTACKING, "battle plan ready")
        timed("execute", lambda: executor.execute(result.plan, army, device, dry_run=dry_run))
        if dry_run:
            logger.info("Dry-run: lewati menunggu layar hasil")
            machine.transition(BotState.HOME, "dry-run complete; result wait skipped")
        else:
            if result_detector is None:
                from vision.result_screen import ResultScreenDetector
                result_detector = ResultScreenDetector()
            if not result_detector.available:
                logger.warning("Detector hasil belum tersedia; timeout tanpa menunggu")
                machine.transition(BotState.HOME, "timeout: result detector unavailable")
            elif wait_for_result(device, result_detector, config.RESULT_TIMEOUT_S, config.RESULT_POLL_S):
                machine.transition(BotState.RESULT, "result screen detected")
                machine.transition(BotState.HOME, "result observed; no navigation action sent")
            else:
                machine.transition(BotState.HOME, "timeout waiting for result screen")
        result.status, result.exit_code = "completed", 0
        return result
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if machine.state == BotState.ATTACKING:
            machine.transition(BotState.HOME, "aborted after error")
        raise
    finally:
        timings["total"] = time.perf_counter() - started
        summary = {
            "timestamp": timestamp, "dry_run": dry_run, "status": result.status,
            "state": machine.state.value,
            "state_history": [BotState.SCOUTING.value] + [event.current.value for event in machine.history],
            "state_events": [asdict(event) for event in machine.history],
            "timing": timings, "loot": asdict(base.loot) if base else None,
            "action_count": len(result.plan.actions) if result.plan else 0,
            "fallback_reason": getattr(strategy, "last_fallback_reason", None) if result.plan else None,
            "error": error,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("cycle status=%s actions=%d total_s=%.4f summary=%s",
                    result.status, summary["action_count"], timings["total"], summary_path)


def build_pipeline(args) -> Pipeline:
    """Construct one strategy/client at startup, caching client failure too."""
    from device import ADBDevice
    from executor import Executor
    from strategy import LLMStrategy
    from strategy.llm import make_openai_llm, resolve_timeout
    from vision import Vision
    from vision.result_screen import ResultScreenDetector

    timeout = resolve_timeout()
    client = None
    failure = None
    try:
        client = make_openai_llm(timeout)
    except Exception as exc:
        failure = exc
        logger.warning("Client LLM tidak tersedia; gunakan fallback strategy: %s", exc)

    def cached_factory(timeout_s):
        if failure is not None:
            raise failure
        return client

    return Pipeline(ADBDevice(serial=args.serial), Vision(),
                    LLMStrategy(llm=client, total_timeout_s=timeout, llm_factory=cached_factory),
                    Executor(debug_out=args.debug_out),
                    ResultScreenDetector() if args.live else None)


def make_parser():
    parser = argparse.ArgumentParser(description="Clash of Clans pipeline (default: satu siklus dry-run)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="satu siklus (default)")
    mode.add_argument("--loop", action="store_true", help="ulang sampai Ctrl+C")
    parser.add_argument("--live", action="store_true", help='aksi device; wajib ketik persis "ya"')
    parser.add_argument("--serial", help="ADB device serial")
    parser.add_argument("--debug-out", default=config.DEBUG_OUT, help="direktori overlay dan JSON")
    return parser


def main(argv=None, *, input_fn=input, max_cycles=None) -> int:
    args = make_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.live:
        try:
            confirmed = input_fn('Mode live mengirim aksi ke HP. Ketik persis "ya": ') == "ya"
        except (EOFError, KeyboardInterrupt):
            confirmed = False
        if not confirmed:
            print("Mode live dibatalkan.")
            return 1
    try:
        pipeline = build_pipeline(args)
        cycles = 0
        while max_cycles is None or cycles < max_cycles:
            result = run_once(pipeline.device, pipeline.vision, pipeline.strategy, pipeline.executor,
                              dry_run=not args.live, debug_out=args.debug_out,
                              result_detector=pipeline.result_detector)
            cycles += 1
            if result.exit_code or not args.loop:
                return result.exit_code
            if max_cycles is None or cycles < max_cycles:
                time.sleep(config.LOOP_DELAY_S)
        return 0
    except KeyboardInterrupt:
        logger.info("Dihentikan oleh user")
        return 130
    except Exception:
        logger.exception("Pipeline gagal")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
