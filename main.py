"""End-to-end pipeline. Pipeline defaults are documented in app_config.py."""

from __future__ import annotations

import argparse
import inspect
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import statistics
import sys
import time
from uuid import uuid4

import app_config as config
from builder_base.notification_guard import guard_heads_up_banner
from core.contracts import BattlePlan, Device, Executor, ScreenProfile, Strategy, Vision
from device.adb import is_zoom_fail_fast
from device.config import ZOOM_OUT_RETRY_SETTLE_S
from executor.loot_filter import loot_ok, skip_base
from executor.navigation import navigate_to_scouting, tap_return_home
from executor.state_machine import BattleStateMachine, BotState, wait_for_result

logger = logging.getLogger(__name__)

# Memori taktik (T51) & pembaca hasil battle (T53) opsional: modul belum ada -> None.
try:
    from strategy.memory import DEFAULT_MEMORY_PATH, StrategyMemory
except ImportError:  # pragma: no cover - tergantung urutan merge
    StrategyMemory = None
    DEFAULT_MEMORY_PATH = Path("debug_out/strategy_memory.json")
try:
    from vision.result_outcome import read_battle_outcome
except ImportError:  # pragma: no cover - tergantung urutan merge
    read_battle_outcome = None

LIVE_DETECTOR_REQUIRED = "detektor layar hasil belum aktif, tambahkan fixture results/"
NAV_DETECTOR_REQUIRED = "detektor UI auto-nav belum aktif, pastikan template UI dan fixture results/ tersedia"
NOT_SCOUTING_MESSAGE = "Bukan layar scouting musuh (bar pasukan siap tidak terdeteksi)."


def make_result_detector():
    from vision.result_screen import ResultScreenDetector
    return ResultScreenDetector()


def make_screen_detector():
    from vision.screen_state import ScreenStateDetector
    return ScreenStateDetector()


def _accepts_kwarg(execute, name: str) -> bool:
    try:
        param = inspect.signature(execute).parameters.get(name)
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (param.KEYWORD_ONLY, param.POSITIONAL_OR_KEYWORD)


def accepts_frame(execute) -> bool:
    """True when executor.execute declares a frame parameter (production Executor).

    Only an explicit ``frame`` counts: Mock/FakeExecutor stand-ins accept
    ``**kwargs`` or nothing and must keep receiving the old call.
    """
    return _accepts_kwarg(execute, "frame")


def action_log(plan) -> list[dict]:
    if not plan:
        return []
    return [{"t_ms": a.t_ms, "type": a.type, "unit": a.unit,
             "pos": list(a.pos) if a.pos else None, "count": a.count, "note": a.note}
            for a in plan.actions]


def save_result_frame(device, directory):
    """Save a real device frame exclusively, never replacing an existing PNG."""
    import cv2

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", device.screenshot())
    if not success:
        raise OSError("Could not encode result screenshot")
    stem = datetime.now().strftime("result_%Y%m%d_%H%M%S")
    index = 0
    while True:
        path = directory / f"{stem}{'_' + str(index) if index else ''}.png"
        try:
            with path.open("xb") as stream:
                stream.write(encoded.tobytes())
            logger.info("Screenshot hasil tersimpan: %s", path)
            return path
        except FileExistsError:
            index += 1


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
    screen_detector: object | None = None
    memory: object | None = None
    outcome_reader: object | None = None


def make_memory(args):
    """``StrategyMemory`` sekali saat start; None bila ``--no-memory``/modul belum ada/gagal."""
    if getattr(args, "no_memory", False) or StrategyMemory is None:
        return None
    path = getattr(args, "memory_file", None) or DEFAULT_MEMORY_PATH
    try:
        return StrategyMemory(path=path)
    except Exception as exc:  # noqa: BLE001 - memori tidak boleh menghentikan bot
        logger.warning("Memori taktik tidak tersedia (%s): %s", path, exc)
        return None


def _int_or_none(value):
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def read_outcome(reader, frame, mode):
    """Baca bintang/persen dari layar hasil; error apa pun -> None (siklus tetap selesai)."""
    if reader is None or frame is None:
        return None
    try:
        outcome = reader(frame, mode=mode)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Gagal membaca hasil battle (%s): %s", mode, exc)
        return None
    if outcome is None:
        return None
    return {"stars": _int_or_none(getattr(outcome, "stars", None)),
            "destruction_pct": _int_or_none(getattr(outcome, "destruction_pct", None))}


def _own_attr(obj, name):
    """Atribut yang benar-benar di-set (dataclass/namespace); Mock tanpa atribut -> None."""
    return getattr(obj, "__dict__", {}).get(name)


def memory_report(path) -> str:
    if StrategyMemory is None:
        return "Memori taktik belum tersedia (strategy.memory tidak ditemukan)."
    return StrategyMemory(path=path).report()


def timing_report(directory):
    """Report reached stages, using stop statuses for old zero-filled JSON.

    Positive screen_size timings preserve measurements from before T8; zero/null
    values represent runs that derive the size from the screenshot instead.
    Raw writing and total still run after early stops (except raw writing when
    the detector is unavailable, before any device access).
    """
    samples = {}
    statuses = dict.fromkeys(("completed", "skipped", "zoom_required", "not_scouting"), 0)
    cycles = 0
    for path in sorted(Path(directory).glob("cycle_*.json")):
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
            timing = summary["timing"]
            if not isinstance(timing, dict):
                raise ValueError("timing must be an object")
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Skip timing report %s: %s", path, exc)
            continue
        cycles += 1
        status = summary.get("status", "unknown")
        statuses[status] = statuses.get(status, 0) + 1
        unrun = set()
        if status in config.TIMING_STOP_AFTER:
            stop = config.TIMING_STOP_AFTER[status]
            # JSON without timing_version predates army-before-loot (T23).
            stages = (config.TIMING_PIPELINE_STAGES
                      if summary.get("timing_version", 1) >= config.TIMING_VERSION
                      else config.TIMING_LEGACY_PIPELINE_STAGES)
            unrun.update(stages[stages.index(stop) + 1:] if stop else stages)
            if status in ("detector_unavailable", "nav_detector_unavailable", "nav_timeout"):
                unrun.add("raw_write")
        for stage, value in timing.items():
            if stage not in unrun and type(value) in (int, float) and math.isfinite(value) and value >= 0:
                if stage == "screen_size" and value == 0:
                    continue
                samples.setdefault(stage, []).append(value)
    print(f"Timing report: {cycles} cycles in {Path(directory)} (seconds)")
    print("Cycle statuses: " + " ".join(f"{status}={count}" for status, count in statuses.items()))
    print(f"{'stage':24} {'n':>5} {'mean_s':>12} {'median_s':>12}")
    stages = list(config.TIMING_STAGES) + sorted(set(samples) - set(config.TIMING_STAGES))
    for stage in stages:
        values = samples.get(stage, [])
        if values:
            print(f"{stage:24} {len(values):5d} {statistics.mean(values):12.6f} {statistics.median(values):12.6f}")
    return cycles


def run_once(device, vision, strategy, executor, *, dry_run=True,
             debug_out=config.DEBUG_OUT, result_detector=None, live_wait_fixed=False,
             clock=None, sleep=None, results_dir=None,
             auto_nav=False, screen_detector=None, memory=None, outcome_reader=None) -> RunResult:
    """Inspect one base and always write a report, including early stops.

    The army bar is checked before loot: without a ready slot the screen is
    not enemy scouting (e.g. Home Village), so the cycle stops as
    not_scouting with exit code 1 and no tap. Rejected loot ends this cycle
    after one proposed/actual skip. The next loop cycle checks orientation
    and zoom again before considering a base.
    Raw PNG encoding/writing is deferred to finally, after execute or an early
    stop; only a frame copy is retained before vision to preserve raw pixels.
    ``memory``/``outcome_reader``: after a live result screen, one read-only screenshot is
    read as ``outcome_reader(frame, mode="home")`` and recorded via
    ``memory.record_episode``; any failure there never breaks the cycle.
    """
    if live_wait_fixed and dry_run:
        raise ValueError("live-wait-fixed wajib dipakai bersama --live")
    if auto_nav and live_wait_fixed:
        raise ValueError("auto-nav tidak boleh bersama --live-wait-fixed")
    clock = time.monotonic if clock is None else clock
    sleep = time.sleep if sleep is None else sleep
    started = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    output = Path(debug_out)
    output.mkdir(parents=True, exist_ok=True)
    cycle_id = uuid4().hex
    summary_path = output / f"cycle_{cycle_id}.json"
    raw_stem = f"raw_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{cycle_id[:8]}"
    machine = BattleStateMachine(dry_run=dry_run)
    timings = dict.fromkeys(config.TIMING_STAGES, None)
    result = RunResult("error", 1, summary_path)
    base = None
    error = None
    battle_start = None
    wait_duration = 0.0
    result_screenshots = []
    mode = "live-wait-fixed" if live_wait_fixed else ("dry-run" if dry_run else "live")
    raw_frame = None
    screen_size = None
    raw_path = None
    raw_error = None
    zoom_out_attempts = 0
    nav_taps = 0
    nav_last_state = None
    army = None
    outcome_info = None
    memory_recorded = False
    banner_info = None
    reader = outcome_reader if outcome_reader is not None else (
        read_battle_outcome if memory is not None else None)

    def record_outcome():
        """One read-only screenshot of the result screen -> outcome + memory episode."""
        nonlocal outcome_info, memory_recorded
        if memory is None and reader is None:
            return
        frame = None
        if reader is not None:
            try:
                frame = device.screenshot()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Gagal screenshot layar hasil: %s", exc)
        outcome_info = read_outcome(reader, frame, "home")
        if memory is None:
            return
        try:
            memory.record_episode(
                mode="home", base=base, army=army, plan=result.plan,
                stars=(outcome_info or {}).get("stars"),
                destruction_pct=(outcome_info or {}).get("destruction_pct"),
                fallback=bool(getattr(strategy, "last_fallback_reason", None)),
                repairs=len(list(getattr(strategy, "last_repairs", ()) or ())),
            )
            memory_recorded = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Gagal merekam memori taktik: %s", exc)

    def timed(stage, operation):
        start = time.perf_counter()
        try:
            return operation()
        finally:
            timings[stage] = time.perf_counter() - start
            logger.info("stage=%s duration_s=%.4f", stage, timings[stage])

    try:
        if auto_nav:
            screen_detector = screen_detector if screen_detector is not None else make_screen_detector()
            if not getattr(screen_detector, "available", True):
                print(NAV_DETECTOR_REQUIRED)
                result.status = "nav_detector_unavailable"
                return result
        if not dry_run and not live_wait_fixed:
            result_detector = result_detector if result_detector is not None else make_result_detector()
            if not result_detector.available:
                print(LIVE_DETECTOR_REQUIRED)
                result.status = "detector_unavailable"
                return result
        if live_wait_fixed:
            logger.info("Mode live-wait-fixed: tidak akan tap setelah action terakhir; "
                        "tunggu 185s; screenshot ke tests/fixtures/results/")
        image = None
        if auto_nav:
            nav, nav_frame = navigate_to_scouting(
                device,
                screen_detector,
                is_scouting_fn=lambda frame: any(s.ready for s in vision.detect_army(frame) or ()),
                dry_run=dry_run,
                clock=clock,
                sleep=sleep,
            )
            nav_taps += nav.taps
            nav_last_state = nav.last_state
            if nav.status == "portrait":
                print("Buka Clash of Clans dulu")
                result.status = "portrait"
                return result
            if nav.status == "dry_run_nav":
                if nav_frame is not None:
                    height, width = nav_frame.shape[:2]
                    screen_size = (width, height)
                    raw_frame = nav_frame.copy()
                result.status, result.exit_code = "dry_run_nav", 0
                return result
            if nav.status != "scouting":
                if nav_frame is not None:
                    height, width = nav_frame.shape[:2]
                    screen_size = (width, height)
                    raw_frame = nav_frame.copy()
                result.status, result.exit_code = f"nav_{nav.status}", 1
                return result
            if nav_frame is not None:
                image = nav_frame
        scouting_started = time.perf_counter()
        if image is None:
            image = timed("screenshot", device.screenshot)
        height, width = image.shape[:2]
        screen_size = (width, height)
        # No separate screen_size call: its timing remains null.
        raw_frame = image.copy()
        if height > width:
            print("Buka Clash of Clans dulu")
            result.status = "portrait"
            return result
        # Banner heads-up Android (alarm/chat) menutupi pita atas: tap deploy tidak sampai
        # ke game. Dry-run hanya log; live swipe-dismiss ke atas lalu screenshot ulang.
        guard = guard_heads_up_banner(device, image, dry_run=dry_run, sleep=sleep)
        if guard.detected:
            banner_info = guard.to_dict()
        if guard.frame is not image and guard.frame is not None:
            image = guard.frame
            height, width = image.shape[:2]
            screen_size = (width, height)
            raw_frame = image.copy()
            if height > width:
                print("Buka Clash of Clans dulu")
                result.status = "portrait"
                return result
        base = timed("analyze_base", lambda: vision.analyze_base(image))
        # Automatic zoom out only in live mode: dry-run never sends a gesture.
        while not dry_run and not base.zoom_ok and zoom_out_attempts < config.MAX_ZOOM_OUT_RETRIES:
            zoom_out_attempts += 1
            try:
                device.zoom_out()
            except NotImplementedError as exc:
                logger.warning("zoom_out otomatis gagal (percobaan %d): %s",
                               zoom_out_attempts, exc)
                break
            except RuntimeError as exc:
                logger.warning("zoom_out otomatis gagal (percobaan %d): %s",
                               zoom_out_attempts, exc)
                if is_zoom_fail_fast(exc):
                    break  # uiautomator2 tidak tersedia: jangan ulang
                if zoom_out_attempts < config.MAX_ZOOM_OUT_RETRIES and ZOOM_OUT_RETRY_SETTLE_S > 0:
                    sleep(ZOOM_OUT_RETRY_SETTLE_S)
                continue
            image = timed("screenshot", device.screenshot)
            height, width = image.shape[:2]
            screen_size = (width, height)
            raw_frame = image.copy()
            if height > width:
                print("Buka Clash of Clans dulu")
                result.status = "portrait"
                return result
            base = timed("analyze_base", lambda: vision.analyze_base(image))
        if not base.zoom_ok:
            print("Silakan zoom out manual di game sebelum analisis ulang.")
            result.status = "zoom_required"
            return result
        # Army first: a ready troop bar is the only proof this is an enemy
        # scouting screen. Home Village can pass analyze_base (e.g. walls on
        # the deploy line), so no tap (skip/attack) may happen before this.
        army = timed("detect_army", lambda: vision.detect_army(image))
        if not any(slot.ready for slot in army or ()):
            print(NOT_SCOUTING_MESSAGE)
            result.status = "not_scouting"
            return result

        def check_loot():
            if loot_ok(base.loot, config.MIN_GOLD, config.MIN_ELIXIR, config.MIN_DARK_ELIXIR):
                return True
            skip_base(device, ScreenProfile((width, height)), dry_run=dry_run)
            return False

        if not timed("loot", check_loot):
            result.status, result.exit_code = "skipped", 0
            return result
        result.plan = timed("plan_attack", lambda: strategy.plan_attack(base, army))
        machine.transition(BotState.ATTACKING, "battle plan ready")

        def execute_plan():
            nonlocal battle_start
            battle_start = clock()
            timings["time_to_first_action"] = time.perf_counter() - scouting_started
            exec_kwargs = {}
            if accepts_frame(executor.execute):
                # Overlay is drawn from the frame already captured: no extra screenshot.
                exec_kwargs["frame"] = image
            if (
                _accepts_kwarg(executor.execute, "should_stop_fn")
                and not dry_run
                and not live_wait_fixed
                and result_detector is not None
            ):
                exec_kwargs["should_stop_fn"] = lambda: bool(
                    result_detector.is_result_screen(device.screenshot())
                )
            if _accepts_kwarg(executor.execute, "clock"):
                exec_kwargs["clock"] = clock
            if _accepts_kwarg(executor.execute, "sleep"):
                exec_kwargs["sleep"] = sleep
            executor.execute(result.plan, army, device, dry_run=dry_run, **exec_kwargs)

        timed("execute", execute_plan)
        if dry_run:
            logger.info("Dry-run: lewati menunggu layar hasil")
            machine.transition(BotState.HOME, "dry-run complete; result wait skipped")
        elif live_wait_fixed:
            wait_started = clock()
            try:
                deadline = battle_start + config.LIVE_WAIT_FIXED_S
                while (remaining := deadline - clock()) > 0:
                    sleep(remaining)
            finally:
                wait_duration = clock() - wait_started
            result_screenshots.append(str(save_result_frame(
                device, results_dir if results_dir is not None else config.RESULTS_FIXTURE_DIR)))
            machine.transition(BotState.HOME, "live-wait-fixed: selesai menunggu 185s, tanpa tap")
        else:
            wait_started = clock()
            try:
                found_result = wait_for_result(
                    device, result_detector, config.RESULT_TIMEOUT_S,
                    config.RESULT_POLL_S, clock=clock, sleep=sleep,
                )
            finally:
                wait_duration = clock() - wait_started
            if found_result:
                machine.transition(BotState.RESULT, "result screen detected")
                record_outcome()
                if auto_nav:
                    home_nav = tap_return_home(
                        device, screen_detector, dry_run=False, clock=clock, sleep=sleep,
                    )
                    nav_taps += home_nav.taps
                    nav_last_state = home_nav.last_state
                    machine.transition(BotState.HOME, home_nav.reason)
                    if home_nav.status == "portrait":
                        print("Buka Clash of Clans dulu")
                        result.status, result.exit_code = "portrait", 1
                        return result
                else:
                    machine.transition(BotState.HOME, "result observed; no navigation action sent")
            else:
                machine.transition(BotState.HOME, "timeout waiting for result screen")
        result.status, result.exit_code = "completed", 0
        return result
    except KeyboardInterrupt:
        result.status, result.exit_code = "interrupted", 130
        error = "KeyboardInterrupt"
        if machine.state in (BotState.ATTACKING, BotState.RESULT):
            machine.transition(BotState.HOME, "aborted by user")
        raise
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if machine.state in (BotState.ATTACKING, BotState.RESULT):
            machine.transition(BotState.HOME, "aborted after error")
        raise
    finally:
        if raw_frame is not None:
            raw_started = time.perf_counter()
            try:
                import cv2

                raw_dir = output / config.RAW_SUBDIR
                raw_dir.mkdir(parents=True, exist_ok=True)
                candidate = raw_dir / f"{raw_stem}.png"
                if not cv2.imwrite(str(candidate), raw_frame,
                                   [cv2.IMWRITE_PNG_COMPRESSION, config.RAW_PNG_COMPRESSION]):
                    raise OSError(f"Could not write raw screenshot: {candidate}")
                raw_path = str(candidate.resolve())
            except Exception as exc:
                raw_error = f"{type(exc).__name__}: {exc}"
                result.status, result.exit_code = "error", 1
                logger.exception("Raw screenshot write failed")
            finally:
                timings["raw_write"] = time.perf_counter() - raw_started
        if raw_path is not None:
            meta = {
                "zoom_ok": base.zoom_ok if base else None,
                "hidden_bottom": base.hidden_bottom if base else None,
                "loot": asdict(base.loot) if base else None,
                "screen_size": screen_size, "screen_size_source": "screenshot",
                "status": result.status, "mode": mode,
                "summary_path": str(summary_path.resolve()), "raw_screenshot": raw_path,
            }
            try:
                (output / config.RAW_SUBDIR / f"{raw_stem}_meta.json").write_text(
                    json.dumps(meta, indent=2), encoding="utf-8")
            except Exception as exc:
                if raw_error is None:
                    raw_error = f"{type(exc).__name__}: {exc}"
                logger.exception("Raw metadata write failed")
        timings["total"] = time.perf_counter() - started
        summary = {
            "timestamp": timestamp, "dry_run": dry_run, "status": result.status,
            "timing_version": config.TIMING_VERSION,
            "mode": mode, "battle_start": battle_start,
            "screen_size": screen_size, "screen_size_source": "screenshot",
            "raw_screenshot": raw_path, "raw_error": raw_error,
            "battle_start_clock": "monotonic seconds",
            "wait_duration_s": wait_duration, "result_screenshots": result_screenshots,
            "state": machine.state.value,
            "state_history": [BotState.SCOUTING.value] + [event.current.value for event in machine.history],
            "state_events": [asdict(event) for event in machine.history],
            "timing": timings, "loot": asdict(base.loot) if base else None,
            "action_count": len(result.plan.actions) if result.plan else 0,
            "actions": action_log(result.plan),
            "zoom_out_attempts": zoom_out_attempts,
            "banner_detected": banner_info is not None,
            "banner_cleared": bool(banner_info and banner_info["cleared"]),
            "notification_banner": banner_info,
            "auto_nav": auto_nav,
            "nav_taps": nav_taps,
            "nav_last_state": nav_last_state,
            "fallback_reason": getattr(strategy, "last_fallback_reason", None) if result.plan else None,
            "repairs": list(getattr(strategy, "last_repairs", ())) if result.plan else [],
            "outcome": outcome_info,
            "memory_recorded": memory_recorded,
            "error": error,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("cycle status=%s actions=%d %s summary=%s",
                    result.status, summary["action_count"],
                    " ".join(f"{stage}={value:.6f}s" if value is not None else f"{stage}=not_run"
                             for stage, value in timings.items()), summary_path)


def build_pipeline(args) -> Pipeline:
    """Construct one strategy/client at startup, caching client failure too."""
    from device import ADBDevice
    from executor import Executor
    from strategy import LLMStrategy
    from strategy.llm import make_openai_llm, resolve_timeout
    from vision import Vision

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

    memory = make_memory(args)
    kwargs = {"memory": memory} if memory is not None and _accepts_kwarg(LLMStrategy, "memory") else {}
    return Pipeline(ADBDevice(serial=args.serial), Vision(),
                    LLMStrategy(llm=client, total_timeout_s=timeout, llm_factory=cached_factory,
                                **kwargs),
                    Executor(debug_out=args.debug_out),
                    getattr(args, "result_detector", None),
                    getattr(args, "screen_detector", None),
                    memory=memory, outcome_reader=read_battle_outcome)


def make_parser():
    parser = argparse.ArgumentParser(description="Clash of Clans pipeline (default: satu siklus dry-run)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="satu siklus (default)")
    mode.add_argument("--loop", action="store_true", help="ulang sampai Ctrl+C")
    parser.add_argument("--live", action="store_true", help='aksi device; wajib ketik persis "ya"')
    parser.add_argument("--live-wait-fixed", action="store_true",
                        help="bersama --live: satu siklus, tunggu 185s lalu simpan screenshot hasil")
    parser.add_argument("--auto-nav", action="store_true",
                        help="navigasi otomatis Ke Beranda/Tempur/Cari Lawan sebelum & sesudah serang")
    parser.add_argument("--serial", help="ADB device serial")
    parser.add_argument("--debug-out", default=config.DEBUG_OUT, help="direktori overlay dan JSON")
    parser.add_argument("--report-timing", metavar="DIR", help="tabel rata-rata/median JSON siklus; tanpa device/LLM")
    parser.add_argument("--mode", choices=("home", "builder"), default="home",
                        help="mode desa: home (default) atau builder (Desa Tukang)")
    parser.add_argument("--bb-fast-deploy", action="store_true",
                        help="khusus --mode builder: deploy cepat tanpa tunggu 3x recharge hero")
    parser.add_argument("--bb-max-stage", type=int, choices=(1, 2), default=2,
                        help="khusus --mode builder: batas stage (1 atau 2, default 2)")
    parser.add_argument("--bb-live-capture", action="store_true",
                        help="khusus --mode builder --live: satu siklus untuk tangkap screenshot hasil BB")
    parser.add_argument("--memory-file", type=Path, default=Path(DEFAULT_MEMORY_PATH),
                        help="file JSON memori taktik (home & builder)")
    parser.add_argument("--no-memory", action="store_true",
                        help="matikan recall & rekam memori taktik")
    parser.add_argument("--report-memory", action="store_true",
                        help="cetak ringkasan memori taktik lalu keluar; tanpa device/LLM")
    return parser


def _loop_memory_kwargs(pipeline) -> dict:
    """memory/outcome_reader pipeline untuk run_once/run_bb_once (satu instance per sesi --loop)."""
    kwargs = {}
    for name in ("memory", "outcome_reader"):
        value = _own_attr(pipeline, name)
        if value is not None:
            kwargs[name] = value
    return kwargs


def _bb_flags_used(argv, args) -> list[str]:
    """Flag --bb-* yang diberikan user (termasuk --bb-max-stage eksplisit bernilai default)."""
    used = [flag for flag, on in (("--bb-fast-deploy", args.bb_fast_deploy),
                                  ("--bb-live-capture", args.bb_live_capture)) if on]
    tokens = list(argv) if argv is not None else sys.argv[1:]
    if args.bb_max_stage != 2 or any(t == "--bb-max-stage" or t.startswith("--bb-max-stage=")
                                     for t in tokens):
        used.append("--bb-max-stage")
    return used


def main_builder(args, *, input_fn=input, max_cycles=None, bb_screen_detector_factory=None) -> int:
    """Jalur --mode builder: gerbang detektor -> konfirmasi "ya" -> satu pipeline, loop siklus."""
    from builder_base.pipeline import (BB_LIVE_DETECTOR_REQUIRED, BB_NAV_DETECTOR_REQUIRED,
                                       build_bb_pipeline, log_bb_catalog_status_once,
                                       run_bb_once)

    args.bb_screen_detector = None
    needs_nav = args.auto_nav
    needs_result = args.live and not args.bb_live_capture
    if needs_nav or needs_result:
        message = BB_NAV_DETECTOR_REQUIRED if needs_nav else BB_LIVE_DETECTOR_REQUIRED
        try:
            if bb_screen_detector_factory is None:
                from builder_base.screen_state import BBScreenStateDetector
                bb_screen_detector_factory = BBScreenStateDetector
            detector = bb_screen_detector_factory()
        except Exception:
            logger.exception("Gagal memuat detektor layar Builder Base")
            print(message)
            return 1
        if needs_nav and not getattr(detector, "available", False):
            print(BB_NAV_DETECTOR_REQUIRED)
            return 1
        if needs_result:
            gate = getattr(detector, "result_available", None)
            if not (getattr(detector, "available", False) if gate is None else gate):
                print(BB_LIVE_DETECTOR_REQUIRED)
                return 1
        args.bb_screen_detector = detector
    if args.live:
        if args.bb_live_capture:
            prompt = ('Mode live Builder Base (capture) mengirim aksi serang ke HP lalu menyimpan '
                      'screenshot hasil tanpa tap kembali. Ketik persis "ya": ')
        elif args.auto_nav:
            prompt = ('Mode live Builder Base + auto-nav mengirim aksi serang dan navigasi UI '
                      'otomatis ke HP. Ketik persis "ya": ')
        else:
            prompt = 'Mode live Builder Base mengirim aksi ke HP. Ketik persis "ya": '
        try:
            confirmed = input_fn(prompt) == "ya"
        except (EOFError, KeyboardInterrupt):
            confirmed = False
        if not confirmed:
            print("Mode live dibatalkan.")
            return 1
    try:
        pipeline = build_bb_pipeline(args)
        # Warning katalog BB sekali saat start (idempoten), bukan spam tiap siklus --loop.
        log_bb_catalog_status_once()
        cycles = 0
        while max_cycles is None or cycles < max_cycles:
            result = run_bb_once(pipeline.device, pipeline.vision, pipeline.strategy, pipeline.executor,
                                 dry_run=not args.live, debug_out=args.debug_out,
                                 screen_detector=pipeline.screen_detector,
                                 auto_nav=args.auto_nav, live_capture=args.bb_live_capture,
                                 max_stage=args.bb_max_stage, fast_deploy=args.bb_fast_deploy,
                                 **_loop_memory_kwargs(pipeline))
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
        logger.exception("Pipeline Builder Base gagal")
        return 1


def main(argv=None, *, input_fn=input, max_cycles=None,
         result_detector_factory=None, screen_detector_factory=None,
         bb_screen_detector_factory=None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.report_memory:
        if args.live or args.loop or args.auto_nav or args.live_wait_fixed or args.bb_live_capture:
            parser.error("--report-memory tidak boleh bersama --live, --loop, --auto-nav, "
                         "--live-wait-fixed, atau --bb-live-capture")
        if args.no_memory:
            parser.error("--report-memory tidak boleh bersama --no-memory")
        print(memory_report(args.memory_file))
        return 0
    if args.mode != "builder":
        bb_flags = _bb_flags_used(argv, args)
        if bb_flags:
            parser.error(f"{', '.join(bb_flags)} hanya untuk --mode builder")
    else:
        if args.report_timing:
            parser.error("--report-timing hanya untuk --mode home")
        if args.live_wait_fixed:
            parser.error("--live-wait-fixed hanya untuk --mode home; "
                         "pakai --mode builder --live --bb-live-capture")
        if args.bb_live_capture and not args.live:
            parser.error("--bb-live-capture wajib dipakai bersama --live")
        if args.bb_live_capture and args.loop:
            parser.error("--bb-live-capture hanya satu siklus; tidak boleh bersama --loop")
        if args.bb_live_capture and args.auto_nav:
            parser.error("--bb-live-capture tidak boleh bersama --auto-nav")
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
        return main_builder(args, input_fn=input_fn, max_cycles=max_cycles,
                            bb_screen_detector_factory=bb_screen_detector_factory)
    if args.report_timing:
        if args.live or args.live_wait_fixed or args.loop or args.auto_nav:
            parser.error("--report-timing tidak boleh bersama --live, --live-wait-fixed, --loop, atau --auto-nav")
        timing_report(args.report_timing)
        return 0
    if args.auto_nav and args.live_wait_fixed:
        parser.error("--auto-nav tidak boleh bersama --live-wait-fixed")
    if args.live_wait_fixed and not args.live:
        parser.error("--live-wait-fixed wajib dipakai bersama --live")
    if args.live_wait_fixed and args.loop:
        parser.error("--live-wait-fixed hanya satu siklus; tidak boleh bersama --loop")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args.result_detector = None
    args.screen_detector = None
    if args.auto_nav:
        try:
            args.screen_detector = (screen_detector_factory or make_screen_detector)()
        except Exception:
            logger.exception("Gagal memuat detektor layar UI auto-nav")
            print(NAV_DETECTOR_REQUIRED)
            return 1
        if not getattr(args.screen_detector, "available", True):
            print(NAV_DETECTOR_REQUIRED)
            return 1
    if args.live and not args.live_wait_fixed:
        try:
            args.result_detector = (result_detector_factory or make_result_detector)()
        except Exception:
            logger.exception("Gagal memuat detektor layar hasil")
            print(LIVE_DETECTOR_REQUIRED)
            return 1
        if not args.result_detector.available:
            print(LIVE_DETECTOR_REQUIRED)
            return 1
    if args.live:
        prompt = (
            'Mode live + auto-nav mengirim aksi serang dan navigasi UI otomatis '
            '(Ke Beranda/Tempur/Cari Lawan) ke HP. Ketik persis "ya": '
            if args.auto_nav
            else 'Mode live mengirim aksi ke HP. Ketik persis "ya": '
        )
        try:
            confirmed = input_fn(prompt) == "ya"
        except (EOFError, KeyboardInterrupt):
            confirmed = False
        if not confirmed:
            print("Mode live dibatalkan.")
            return 1
    try:
        pipeline = build_pipeline(args)
        cycles = 0
        consecutive_skips = 0
        while max_cycles is None or cycles < max_cycles:
            result = run_once(pipeline.device, pipeline.vision, pipeline.strategy, pipeline.executor,
                              dry_run=not args.live, debug_out=args.debug_out,
                              result_detector=pipeline.result_detector,
                              live_wait_fixed=args.live_wait_fixed,
                              auto_nav=args.auto_nav,
                              screen_detector=pipeline.screen_detector,
                              **_loop_memory_kwargs(pipeline))
            cycles += 1
            if result.exit_code or not args.loop:
                return result.exit_code
            if result.status == "skipped":
                consecutive_skips += 1
                if consecutive_skips >= config.MAX_SKIPS:
                    msg = (
                        f"Batas skip berturut-turut tercapai "
                        f"({consecutive_skips}/{config.MAX_SKIPS}); menghentikan loop."
                    )
                    logger.warning(msg)
                    print(msg)
                    return 1
            elif result.status == "completed":
                consecutive_skips = 0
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
