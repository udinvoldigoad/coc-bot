"""Pipeline end-to-end Builder Base (Desa Tukang): satu siklus Stage 1 (+ Stage 2 opsional).

Urutan satu siklus (``run_bb_once``):

1. Gerbang keamanan SEBELUM menyentuh device (detektor auto-nav / detektor layar hasil).
2. Navigasi opsional ``BB_HOME -> BB_MATCHING -> STAGE_1_SCOUTING`` (``auto_nav``).
3. Stage 1: screenshot, cek portrait, guard banner notifikasi Android (``notification_guard``;
   dry-run hanya log, live swipe-dismiss ke atas), ``analyze_base`` (+ zoom_out otomatis
   hanya live, maks ``MAX_ZOOM_OUT_RETRIES``; uiautomator2 tidak tersedia = fail-fast),
   ``detect_army`` (tanpa slot ready = bukan layar scouting, 0 tap), rekomendasi swap troop
   (``swapper``; dry-run / belum dikalibrasi = 0 tap), plan, execute.
   Builder Base tidak punya loot filter / tombol Next: lawan yang didapat selalu diserang.
4. Pasca Stage 1: dry-run selesai; ``live_capture`` menunggu lalu menyimpan screenshot hasil
   tanpa tap; live normal mem-poll Stage 2 / layar hasil, menyerang Stage 2 bila muncul,
   lalu (``auto_nav``) men-tap Return Home.
5. ``finally``: raw screenshot per stage + ``bb_cycle_<id>.json`` selalu ditulis.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import inspect
import json
import logging
from pathlib import Path
import shutil
import time
from typing import Any
from uuid import uuid4

import app_config
from core.contracts import BattlePlan, Device
from device.adb import is_zoom_fail_fast
from device.config import ZOOM_OUT_RETRY_SETTLE_S

from . import catalog as bb_catalog
from .config import BB_DATA_VERIFIED_LIVE, BB_STAGE_WAIT_TIMEOUT_S
from .contracts import BBBattleContext
from .executor import BBExecutor
from .navigation import bb_navigate_to_scouting, bb_tap_return_home
from .notification_guard import guard_heads_up_banner
from .screen_state import BBScreenStateDetector
from .state_machine import BBBattleStateMachine, BBBotState, wait_stage_outcome
from .strategy import BBStrategy
from .swapper import execute_bb_swaps, plan_bb_swaps
from .vision import BBVision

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

BB_LIVE_DETECTOR_REQUIRED = (
    "Detektor layar hasil Builder Base belum dikalibrasi (template "
    "builder_base/templates/ui/bb_result_return_icon.png belum ada). Tangkap layar hasil "
    "dulu dengan --mode builder --live --bb-live-capture, lalu ikuti "
    "builder_base/templates/README.md."
)
BB_NAV_DETECTOR_REQUIRED = (
    "Detektor UI auto-nav Builder Base belum dikalibrasi (template bb_home / bb_find_now / "
    "bb_result di builder_base/templates/ui/ belum lengkap). Ikuti "
    "builder_base/templates/README.md."
)
BB_NOT_SCOUTING_MESSAGE = "Bukan layar scouting Builder Base (bar pasukan siap tidak terdeteksi)."
PORTRAIT_MESSAGE = "Buka Clash of Clans dulu"
ZOOM_MESSAGE = "Silakan zoom out manual di game sebelum analisis ulang."

MAX_ZOOM_OUT_RETRIES = app_config.MAX_ZOOM_OUT_RETRIES
BB_CAPTURE_WAIT_S = 120.0
BB_CAPTURE_SUBDIR = "bb_results"
BB_STOP_STATES_STAGE_1 = frozenset(("bb_result", "bb_stage_2_scouting"))
BB_STOP_STATES_STAGE_2 = frozenset(("bb_result",))

_catalog_status_logged = False


def log_bb_catalog_status_once() -> None:
    """Warning katalog BB belum diverifikasi live: SEKALI per proses, saat start.

    Memicu warning katalog sekarang (bukan di tengah siklus pertama) dan menandai
    flag katalog, sehingga lookup di siklus ``--loop`` berikutnya tidak log ulang.
    """
    global _catalog_status_logged
    if _catalog_status_logged:
        return
    _catalog_status_logged = True
    if BB_DATA_VERIFIED_LIVE:
        return
    warn = getattr(bb_catalog, "_warn_unverified", None)
    if callable(warn):
        warn()


@dataclass
class BBRunResult:
    status: str
    exit_code: int
    summary_path: Path
    stage_1_plan: BattlePlan | None = None
    stage_2_plan: BattlePlan | None = None
    stages_played: int = 0


@dataclass
class BBPipeline:
    device: Device
    vision: BBVision
    strategy: BBStrategy
    executor: BBExecutor
    screen_detector: object | None = None
    memory: object | None = None
    outcome_reader: Callable[..., Any] | None = None


@dataclass
class _Frames:
    stage_1: Any = None
    stage_2: Any = None
    sizes: dict[str, Any] = field(default_factory=dict)


def _action_log(plan: BattlePlan | None) -> list[dict]:
    if not plan:
        return []
    return [{"t_ms": a.t_ms, "type": a.type, "unit": a.unit,
             "pos": list(a.pos) if a.pos else None, "count": a.count, "note": a.note}
            for a in plan.actions]


def _is_portrait(frame) -> bool:
    shape = getattr(frame, "shape", None)
    return shape is not None and len(shape) >= 2 and shape[0] > shape[1]


def _any_ready(army) -> bool:
    return any(slot.ready for slot in army or ())


def _result_gate(detector) -> bool:
    """``result_available`` bila ada; mock tanpa atribut itu jatuh ke ``available``."""
    value = getattr(detector, "result_available", None)
    if value is None:
        value = getattr(detector, "available", False)
    return bool(value)


def _plan_stage(strategy, base, army, stage: int, fast_deploy: bool) -> BattlePlan:
    plan_stage = getattr(strategy, "plan_stage", None)
    if plan_stage is None:
        return strategy.plan_attack(base, army)
    try:
        params = inspect.signature(plan_stage).parameters
    except (TypeError, ValueError):
        params = {}
    if "fast_deploy" in params:
        return plan_stage(base, army, stage=stage, fast_deploy=fast_deploy)
    return plan_stage(base, army, stage=stage)


def _accepts_kwarg(fn, name: str) -> bool:
    """True bila ``fn`` mendeklarasikan parameter ``name`` secara eksplisit (bukan ``**kwargs``)."""
    try:
        param = inspect.signature(fn).parameters.get(name)
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (param.KEYWORD_ONLY, param.POSITIONAL_OR_KEYWORD)


def make_memory(args) -> Any:
    """``StrategyMemory`` sekali saat start; None bila ``--no-memory``/modul belum ada/gagal."""
    if getattr(args, "no_memory", False) or StrategyMemory is None:
        return None
    path = getattr(args, "memory_file", None) or DEFAULT_MEMORY_PATH
    try:
        return StrategyMemory(path=path)
    except Exception as exc:  # noqa: BLE001 - memori tidak boleh menghentikan bot
        logger.warning("Memori taktik tidak tersedia (%s): %s", path, exc)
        return None


def _int_or_none(value) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def read_outcome(reader, frame, mode: str) -> dict | None:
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


def _save_png(frame, directory: Path, stem: str) -> Path:
    """Tulis PNG secara eksklusif (tidak pernah menimpa file lama)."""
    import cv2

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", frame)
    if not ok:
        raise OSError("Could not encode Builder Base screenshot")
    index = 0
    while True:
        path = directory / f"{stem}{'_' + str(index) if index else ''}.png"
        try:
            with path.open("xb") as stream:
                stream.write(encoded.tobytes())
            return path
        except FileExistsError:
            index += 1


def run_bb_once(
    device,
    vision,
    strategy,
    executor,
    *,
    dry_run: bool = True,
    debug_out=app_config.DEBUG_OUT,
    screen_detector=None,
    auto_nav: bool = False,
    live_capture: bool = False,
    max_stage: int = 2,
    fast_deploy: bool = False,
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
    capture_dir=None,
    capture_wait_s: float = BB_CAPTURE_WAIT_S,
    memory=None,
    outcome_reader=None,
) -> BBRunResult:
    """Jalankan satu siklus battle Builder Base dan selalu tulis ``bb_cycle_<id>.json``.

    ``memory`` (``StrategyMemory``) merekam episode setelah battle live selesai;
    ``outcome_reader(frame, mode="builder")`` membaca bintang/persen layar hasil (default
    ``vision.result_outcome.read_battle_outcome`` bila tersedia). Keduanya aman gagal.
    """
    if live_capture and dry_run:
        raise ValueError("bb-live-capture wajib dipakai bersama --live")
    if live_capture and auto_nav:
        raise ValueError("bb-live-capture tidak boleh bersama auto-nav")
    if max_stage not in (1, 2):
        raise ValueError(f"max_stage harus 1 atau 2, dapat {max_stage!r}")
    clock = time.monotonic if clock is None else clock
    sleep = time.sleep if sleep is None else sleep

    started = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    output = Path(debug_out)
    output.mkdir(parents=True, exist_ok=True)
    cycle_id = uuid4().hex
    summary_path = output / f"bb_cycle_{cycle_id}.json"
    raw_stem = f"bb_raw_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{cycle_id[:8]}"
    run_mode = "live-capture" if live_capture else ("dry-run" if dry_run else "live")

    initial = BBBotState.BB_HOME if auto_nav else BBBotState.STAGE_1_SCOUTING
    machine = BBBattleStateMachine(initial, dry_run=dry_run, clock=clock)
    result = BBRunResult("error", 1, summary_path)
    frames = _Frames()
    timings: dict[str, float | None] = {}
    fallback_reasons: list[str | None] = []
    repairs: list[str] = []
    capture_screenshots: list[str] = []
    raw_screenshots: dict[str, str] = {}
    raw_error = None
    error = None
    zoom_out_attempts = 0
    nav_taps = 0
    nav_last_state = None
    effective_max_stage = max_stage
    overlays: dict[str, str] = {}
    stage_data: dict[int, dict[str, Any]] = {}
    outcome_info: dict | None = None
    memory_recorded = 0
    stage_1_swaps: dict | None = None
    banner_events: list[dict] = []
    # Frame hasil BB sudah ada dari wait_stage_outcome: membaca hasil tidak butuh screenshot.
    reader = outcome_reader if outcome_reader is not None else read_battle_outcome
    attack_started = started

    def timed(stage, operation):
        t0 = time.perf_counter()
        try:
            return operation()
        finally:
            timings[stage] = time.perf_counter() - t0

    def stop(status: str, exit_code: int = 1, message: str | None = None) -> BBRunResult:
        if message:
            print(message)
        result.status, result.exit_code = status, exit_code
        return result

    def army_ready_fn(frame) -> bool:
        return _any_ready(vision.detect_army(frame))

    def analyze_with_zoom(image, key: str):
        """``analyze_base`` + zoom_out otomatis khusus live; dry-run 0 gestur."""
        nonlocal zoom_out_attempts
        base = timed(f"{key}_analyze_base", lambda: vision.analyze_base(image))
        attempts = 0
        while not dry_run and not base.zoom_ok and attempts < MAX_ZOOM_OUT_RETRIES:
            attempts += 1
            zoom_out_attempts += 1
            try:
                device.zoom_out()
            except NotImplementedError as exc:
                logger.warning("BB zoom_out otomatis tidak didukung (percobaan %d): %s", attempts, exc)
                break
            except RuntimeError as exc:
                logger.warning("BB zoom_out otomatis gagal (percobaan %d): %s", attempts, exc)
                if is_zoom_fail_fast(exc):
                    break  # uiautomator2 tidak tersedia: jangan ulang
                if attempts < MAX_ZOOM_OUT_RETRIES and ZOOM_OUT_RETRY_SETTLE_S > 0:
                    sleep(ZOOM_OUT_RETRY_SETTLE_S)
                continue
            image = timed(f"{key}_screenshot", device.screenshot)
            setattr(frames, key, image.copy())
            if _is_portrait(image):
                return None, image
            base = timed(f"{key}_analyze_base", lambda: vision.analyze_base(image))
        return base, image

    def clear_banner(image, key: str):
        """Guard banner heads-up Android sebelum analisis; dry-run = 0 aksi device."""
        guard = guard_heads_up_banner(device, image, dry_run=dry_run, sleep=sleep)
        if guard.detected:
            banner_events.append({"stage": key, **guard.to_dict()})
        if guard.frame is not image and guard.frame is not None:
            setattr(frames, key, guard.frame.copy())
            return guard.frame
        return image

    def record_plan(plan: BattlePlan, stage: int, base, army) -> None:
        reason = getattr(strategy, "last_fallback_reason", None)
        stage_repairs = list(getattr(strategy, "last_repairs", ()) or ())
        fallback_reasons.append(reason)
        repairs.extend(stage_repairs)
        stage_data[stage] = {"base": base, "army": army, "plan": plan,
                             "fallback": bool(reason), "repairs": len(stage_repairs)}

    def record_memory(outcome: dict | None) -> None:
        """Rekam episode Stage 1 (dan Stage 2 bila dieksekusi); error tidak memutus siklus."""
        nonlocal memory_recorded
        if memory is None:
            return
        stars = outcome.get("stars") if outcome else None
        pct = outcome.get("destruction_pct") if outcome else None
        reached_stage_2 = frames.stage_2 is not None
        episodes = []
        if 1 in stage_data:
            if reached_stage_2:
                # Stage 1 100% (Stage 2 terbuka) = menang, apa pun hasil akhir Stage 2.
                episodes.append((1, None, 100, 2))
            else:
                episodes.append((1, stars, pct, 1))
        if 2 in stage_data and result.stages_played >= 2:
            episodes.append((2, stars, pct, 2))
        for stage, ep_stars, ep_pct, played in episodes:
            data = stage_data[stage]
            try:
                memory.record_episode(
                    mode="builder", base=data["base"], army=data["army"], plan=data["plan"],
                    stars=ep_stars, destruction_pct=ep_pct, stage=stage, stages_played=played,
                    fallback=data["fallback"], repairs=data["repairs"],
                )
                memory_recorded += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning("Gagal merekam memori taktik BB stage %d: %s", stage, exc)

    def make_should_stop(stop_states) -> Callable[[], bool] | None:
        if dry_run or live_capture:
            return None

        def should_stop() -> bool:
            frame = device.screenshot()
            # Frame poll terakhir dipakai guard kartu mati executor (0 screenshot tambahan).
            should_stop.last_frame = frame
            if _is_portrait(frame):
                return True
            obs = screen_detector.classify(frame, scouting_army_fn=army_ready_fn)
            return getattr(obs, "state", "unknown") in stop_states

        should_stop.last_frame = None
        return should_stop

    def execute(plan, army, stage: int, frame, stop_states) -> None:
        kwargs = {}
        if _accepts_kwarg(executor.execute, "overlay_name"):
            # Nama unik per siklus: --loop / run berulang tidak menimpa overlay lama.
            kwargs["overlay_name"] = f"bb_stage{stage}_overlay_{cycle_id[:8]}.png"
        executor.execute(plan, army, device, dry_run=dry_run, stage=stage, frame=frame,
                         should_stop_fn=make_should_stop(stop_states), clock=clock, sleep=sleep,
                         **kwargs)
        path = getattr(executor, "last_overlay_path", None) if kwargs else None
        if isinstance(path, Path) and path.is_file():
            overlays[f"stage_{stage}_overlay"] = str(path.resolve())
            try:  # salinan "terbaru" dengan nama lama agar alat/tes lama tetap menemukannya
                shutil.copyfile(path, path.with_name(f"bb_stage{stage}_overlay.png"))
            except OSError as exc:
                logger.warning("Gagal menyalin overlay terbaru BB stage %d: %s", stage, exc)

    try:
        # ---------- Gerbang keamanan: 0 panggilan device sebelum lolos ----------
        if auto_nav:
            screen_detector = screen_detector or BBScreenStateDetector()
            if not getattr(screen_detector, "available", False):
                return stop("nav_detector_unavailable", message=BB_NAV_DETECTOR_REQUIRED)
        if not dry_run and not live_capture:
            screen_detector = screen_detector or BBScreenStateDetector()
            if not _result_gate(screen_detector):
                return stop("detector_unavailable", message=BB_LIVE_DETECTOR_REQUIRED)
            if max_stage >= 2 and getattr(screen_detector, "stage2_available", None) is False:
                logger.warning(
                    "Template Stage 2 Builder Base (bb_stage2_banner_icon.png) belum tersedia; "
                    "effective_max_stage diturunkan dari %d ke 1.",
                    max_stage,
                )
                effective_max_stage = 1

        # ---------- Navigasi opsional ----------
        image = None
        if auto_nav:
            nav, nav_frame = timed("navigate", lambda: bb_navigate_to_scouting(
                device, screen_detector, is_scouting_fn=army_ready_fn,
                dry_run=dry_run, clock=clock, sleep=sleep,
            ))
            nav_taps += nav.taps
            nav_last_state = nav.last_state
            if nav.status == "portrait":
                return stop("portrait", message=PORTRAIT_MESSAGE)
            if nav.status == "dry_run_nav":
                if nav_frame is not None:
                    frames.stage_1 = nav_frame.copy()
                return stop("dry_run_nav", 0)
            if nav.status != "scouting":
                return stop(f"nav_{nav.status}")
            machine.transition(BBBotState.BB_MATCHING, "auto-nav: mencari lawan")
            machine.transition(BBBotState.STAGE_1_SCOUTING, nav.reason)
            image = nav_frame
        # Waktu ke aksi pertama dihitung pasca-navigasi (tanpa awan matchmaking), seperti HV.
        attack_started = time.perf_counter()

        # ---------- Stage 1 ----------
        if image is None:
            image = timed("stage_1_screenshot", device.screenshot)
        frames.stage_1 = image.copy()
        if _is_portrait(image):
            return stop("portrait", message=PORTRAIT_MESSAGE)
        image = clear_banner(image, "stage_1")
        if _is_portrait(image):
            return stop("portrait", message=PORTRAIT_MESSAGE)
        base1, image = analyze_with_zoom(image, "stage_1")
        if base1 is None:
            return stop("portrait", message=PORTRAIT_MESSAGE)
        if not base1.zoom_ok:
            return stop("zoom_required", message=ZOOM_MESSAGE)
        army1 = timed("stage_1_detect_army", lambda: vision.detect_army(image))
        if not _any_ready(army1):
            return stop("not_scouting", message=BB_NOT_SCOUTING_MESSAGE)
        try:  # swap troop pra-serangan: error apa pun tidak boleh memutus battle
            swap_plan = plan_bb_swaps(base1, army1, stage=1, memory=memory)
            swap_plan, swapped_army, swapped_image = execute_bb_swaps(
                device, vision, swap_plan, army1, dry_run=dry_run, image=image, sleep=sleep)
            if swap_plan.executed and _any_ready(swapped_army):
                army1, image = swapped_army, swapped_image
                frames.stage_1 = image.copy()
            stage_1_swaps = swap_plan.to_dict()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Swap troop BB dilewati karena error: %s", exc)
            stage_1_swaps = {"error": f"{type(exc).__name__}: {exc}"}
        result.stage_1_plan = timed("stage_1_plan", lambda: _plan_stage(
            strategy, base1, army1, 1, fast_deploy))
        record_plan(result.stage_1_plan, 1, base1, army1)
        machine.transition(BBBotState.STAGE_1_ATTACKING, "rencana Stage 1 siap")
        timings["time_to_first_action"] = time.perf_counter() - attack_started
        timed("stage_1_execute", lambda: execute(
            result.stage_1_plan, army1, 1, image, BB_STOP_STATES_STAGE_1))
        result.stages_played = 1

        # ---------- Pasca Stage 1 ----------
        if dry_run:
            machine.transition(BBBotState.BB_HOME, "dry-run selesai; tunggu hasil dilewati")
            return stop("completed", 0)

        if live_capture:
            wait_started = clock()
            deadline = wait_started + capture_wait_s
            while (remaining := deadline - clock()) > 0:
                sleep(remaining)
            directory = Path(capture_dir) if capture_dir is not None else output / BB_CAPTURE_SUBDIR
            frame = device.screenshot()
            path = _save_png(frame, directory, datetime.now().strftime("bb_result_%Y%m%d_%H%M%S"))
            capture_screenshots.append(str(path))
            print(f"Screenshot hasil Builder Base tersimpan: {path}")
            machine.transition(BBBotState.BB_HOME, "live-capture: screenshot hasil disimpan, tanpa tap")
            return stop("completed", 0)

        def is_stage2_scouting(frame) -> bool:
            obs = screen_detector.classify(frame, scouting_army_fn=army_ready_fn)
            return getattr(obs, "state", None) == "bb_stage_2_scouting"

        outcome, outcome_frame = timed("stage_1_wait", lambda: wait_stage_outcome(
            device, screen_detector,
            is_stage2_scouting_fn=is_stage2_scouting if effective_max_stage >= 2 else None,
            timeout_s=BB_STAGE_WAIT_TIMEOUT_S, clock=clock, sleep=sleep,
        ))

        if outcome == "stage_2" and outcome_frame is not None:
            machine.transition(BBBotState.STAGE_2_TRANSITION, "Stage 1 100%: pindah ke Stage 2")
            machine.transition(BBBotState.STAGE_2_SCOUTING, "layar scouting Stage 2 terdeteksi")
            stage2_frame = outcome_frame
            frames.stage_2 = stage2_frame.copy()
            stage2_frame = clear_banner(stage2_frame, "stage_2")
            if _is_portrait(stage2_frame):
                machine.abort("portrait saat Stage 2")
                return stop("portrait", message=PORTRAIT_MESSAGE)
            base2, stage2_frame = analyze_with_zoom(stage2_frame, "stage_2")
            if base2 is None:
                machine.abort("portrait saat Stage 2")
                return stop("portrait", message=PORTRAIT_MESSAGE)
            if not base2.zoom_ok:
                machine.abort("Stage 2 butuh zoom out manual")
                return stop("zoom_required", message=ZOOM_MESSAGE)
            army2 = timed("stage_2_detect_army", lambda: vision.detect_army(stage2_frame))
            if _any_ready(army2):
                result.stage_2_plan = timed("stage_2_plan", lambda: _plan_stage(
                    strategy, base2, army2, 2, fast_deploy))
                record_plan(result.stage_2_plan, 2, base2, army2)
                machine.transition(BBBotState.STAGE_2_ATTACKING, "rencana Stage 2 siap")
                timed("stage_2_execute", lambda: execute(
                    result.stage_2_plan, army2, 2, stage2_frame, BB_STOP_STATES_STAGE_2))
                result.stages_played = 2
            else:
                logger.warning("Stage 2: tidak ada slot ready; hanya menunggu layar hasil")
            outcome, outcome_frame = timed("stage_2_wait", lambda: wait_stage_outcome(
                device, screen_detector, is_stage2_scouting_fn=None,
                timeout_s=BB_STAGE_WAIT_TIMEOUT_S, clock=clock, sleep=sleep,
            ))

        if outcome == "result":
            machine.transition(BBBotState.BB_RESULT, "layar hasil Builder Base terdeteksi")
            outcome_info = read_outcome(reader, outcome_frame, "builder")
            record_memory(outcome_info)
            if auto_nav:
                home_nav = bb_tap_return_home(device, screen_detector, dry_run=False,
                                              clock=clock, sleep=sleep)
                nav_taps += home_nav.taps
                nav_last_state = home_nav.last_state
                machine.transition(BBBotState.BB_HOME, home_nav.reason)
                if home_nav.status == "portrait":
                    return stop("portrait", message=PORTRAIT_MESSAGE)
            else:
                machine.transition(BBBotState.BB_HOME, "hasil terlihat; tanpa aksi navigasi")
            return stop("completed", 0)
        if outcome == "portrait":
            machine.abort("layar portrait saat menunggu hasil")
            return stop("portrait", message=PORTRAIT_MESSAGE)
        machine.abort("timeout menunggu layar hasil / Stage 2")
        return stop("timeout", 1)
    except KeyboardInterrupt:
        result.status, result.exit_code = "interrupted", 130
        error = "KeyboardInterrupt"
        machine.abort("dihentikan oleh pengguna (KeyboardInterrupt)")
        raise
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        machine.abort("dibatalkan karena error")
        raise
    finally:
        raw_started = time.perf_counter()
        for key in ("stage_1", "stage_2"):
            frame = getattr(frames, key)
            if frame is None:
                continue
            try:
                import cv2

                raw_dir = output / app_config.RAW_SUBDIR
                raw_dir.mkdir(parents=True, exist_ok=True)
                candidate = raw_dir / f"{raw_stem}_{key}.png"
                if not cv2.imwrite(str(candidate), frame,
                                   [cv2.IMWRITE_PNG_COMPRESSION, app_config.RAW_PNG_COMPRESSION]):
                    raise OSError(f"Could not write raw screenshot: {candidate}")
                raw_screenshots[key] = str(candidate.resolve())
            except Exception as exc:  # noqa: BLE001 - laporan tetap ditulis
                raw_error = f"{type(exc).__name__}: {exc}"
                result.status, result.exit_code = "error", 1
                logger.exception("BB raw screenshot write failed")
        timings["raw_write"] = time.perf_counter() - raw_started
        timings["total"] = time.perf_counter() - started
        summary = {
            "timestamp": timestamp,
            "mode": "builder",
            "run_mode": run_mode,
            "dry_run": dry_run,
            "status": result.status,
            "stages_played": result.stages_played,
            "max_stage": max_stage,
            "effective_max_stage": effective_max_stage,
            "fast_deploy": fast_deploy,
            "state": machine.state.value,
            "state_history": [initial.value] + [str(event.current) for event in machine.history],
            "state_events": [
                {**asdict(event), "previous": str(event.previous), "current": str(event.current)}
                for event in machine.history
            ],
            "timing": timings,
            "stage_1_action_count": len(result.stage_1_plan.actions) if result.stage_1_plan else 0,
            "stage_1_actions": _action_log(result.stage_1_plan),
            "stage_2_action_count": len(result.stage_2_plan.actions) if result.stage_2_plan else 0,
            "stage_2_actions": _action_log(result.stage_2_plan),
            "zoom_out_attempts": zoom_out_attempts,
            "banner_detected": bool(banner_events),
            "banner_cleared": any(event["cleared"] for event in banner_events),
            "notification_banner": banner_events,
            "auto_nav": auto_nav,
            "nav_taps": nav_taps,
            "nav_last_state": nav_last_state,
            "capture_screenshots": capture_screenshots,
            "raw_screenshots": raw_screenshots,
            **overlays,
            "outcome": outcome_info,
            "memory_episodes_recorded": memory_recorded,
            "stage_1_swaps": stage_1_swaps,
            "raw_error": raw_error,
            "fallback_reasons": fallback_reasons,
            "repairs": repairs,
            "error": error,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("BB cycle status=%s stages=%d summary=%s",
                    result.status, result.stages_played, summary_path)


def build_bb_pipeline(args) -> BBPipeline:
    """Bangun pipeline BB; client LLM dibuat SEKALI saat start (kegagalan juga di-cache)."""
    from device import ADBDevice
    from strategy.llm import make_openai_llm, resolve_timeout

    log_bb_catalog_status_once()
    timeout = resolve_timeout()
    client = None
    failure = None
    try:
        client = make_openai_llm(timeout)
    except Exception as exc:  # noqa: BLE001
        failure = exc
        logger.warning("Client LLM tidak tersedia; Builder Base pakai fallback rule-based: %s", exc)

    def cached_factory(timeout_s):
        if failure is not None:
            raise failure
        return client

    fast_deploy = bool(getattr(args, "bb_fast_deploy", False))
    memory = make_memory(args)
    kwargs = {"memory": memory} if memory is not None and _accepts_kwarg(BBStrategy, "memory") else {}
    strategy = BBStrategy(llm=client, total_timeout_s=timeout, llm_factory=cached_factory,
                          context=BBBattleContext(fast_deploy=fast_deploy), **kwargs)
    return BBPipeline(ADBDevice(serial=args.serial), BBVision(), strategy,
                      BBExecutor(debug_out=args.debug_out),
                      getattr(args, "bb_screen_detector", None),
                      memory=memory, outcome_reader=read_battle_outcome)
