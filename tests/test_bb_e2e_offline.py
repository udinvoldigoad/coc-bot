"""T61: Full Offline E2E Replay gabungan Wave 15 pada 5 base nyata ``bb_pro_live_2``.

Menguji integrasi utuh ``notification_guard`` + ``BBVision`` + ``plan_bb_swaps`` +
``BBStrategy`` + ``BBExecutor`` + ``StrategyMemory`` menggunakan ``FakeDevice`` (0 tap ke HP).
Bila folder lokal ``bb_pro_live_2/raw`` tidak ada (mis. di CI publik), seluruh test yang
membutuhkan tangkapan layar pribadi otomatis di-skip bersih.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from builder_base import config as bb_config
from builder_base import notification_guard as ng
from builder_base import pipeline as bbp
from builder_base import swapper as sw
from builder_base.boundary import _floor_geometry, _red_boundary
from builder_base.executor import BBExecutor, _is_safe_battlefield_point
from builder_base.screen_state import BBScreenObservation
from builder_base.strategy import (
    BB_BABY_DRAGON_CAMP_GAP_REF,
    BB_CC_MORTAR_HOLD_MS,
    BB_CC_WHEELS_ROLL_MS,
    BB_MICRO_AFTER_LAST_DEPLOY_MS,
    BBStrategy,
)
from builder_base.vision import BBVision
from core.contracts import ArmySlot, ScreenProfile
from core.fakes import FakeDevice, sample_base
from strategy.memory import AVOID_SCORE, WIN_SCORE, StrategyMemory, score_episode
from vision.tools.auto_army import bottom_center
from vision.tools.crop_templates import read_image

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(
    os.environ.get(
        "BB_PRO_LIVE_2_DIR",
        r"D:\Poject-2026\Clash-of-Clans-AutoPilot\debug_out\bb_pro_live_2\raw",
    )
)
REVIEW_OVERLAY_PATH = REPO_ROOT / "debug_out" / "t61_review" / "e2e_ashraf_after_wave15.png"

ALARM_BANNER_FILE = "bb_raw_20261206_035941_75566ac9_stage_1.png"  # MESTRE DO MAGOS (Alarm 04.00)
CLEAN_BASE_FILES: tuple[tuple[str, str], ...] = (
    ("bb_raw_20261206_035811_51ceb3ee_stage_1.png", "Ye zaw"),
    ("bb_raw_20261206_040110_89723b91_stage_1.png", "charlie"),
    ("bb_raw_20261206_040242_3c13335b_stage_1.png", "SARA"),
    ("bb_raw_20261206_040435_67611266_stage_1.png", "Ashraf"),
)
ASHRAF_FILE = "bb_raw_20261206_040435_67611266_stage_1.png"
REQUIRED_CORE_BUILDINGS = {"BuilderHall", "Crusher", "AirBombs", "MultiMortar", "Firecrackers"}

needs_raw = pytest.mark.skipif(
    not RAW_DIR.is_dir(),
    reason="Folder raw pribadi bb_pro_live_2 tidak tersedia (aman di-skip pada CI)",
)


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        dt = max(0.0, float(seconds))
        self.sleeps.append(dt)
        self.now += dt


class ScriptedBBDetector:
    """Detektor state BB deterministik untuk simulasi live E2E tanpa HP."""

    def __init__(self, states: list[str]) -> None:
        self.states = list(states)
        self.available = True
        self.result_available = True
        self.stage2_available = True

    def classify(self, img: np.ndarray, *, scouting_army_fn=None) -> BBScreenObservation:
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        pos = (1200, 914) if state in ("bb_home", "bb_attack_menu", "bb_result") else None
        stage = {"bb_scouting": 1, "bb_stage_2_scouting": 2}.get(state)
        return BBScreenObservation(state=state, confidence=1.0, action_pos=pos, stage=stage)

    def is_result_screen(self, img: np.ndarray) -> bool:
        return self.classify(img).state == "bb_result"


def _load_raw(filename: str) -> np.ndarray:
    path = RAW_DIR / filename
    if not path.is_file():
        pytest.skip(f"File raw bb_pro_live_2 tidak ditemukan: {filename}")
    img = read_image(path)
    assert img is not None and img.shape == (1080, 2400, 3), f"Gambar raw invalid: {path}"
    return img


def _resize(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if (img.shape[1], img.shape[0]) == size:
        return img
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _side_from_note(note: str) -> str | None:
    if "sisi " not in note:
        return None
    return note.split("sisi ", 1)[1].split()[0]


def _assert_cannon_cart_even_4_toggles_and_ability_timing(plan) -> None:
    deploys = [a for a in plan.actions if a.type == "deploy"]
    abilities = [a for a in plan.actions if a.type == "hero_ability"]
    assert deploys and abilities

    last_deploy_ms = max(a.t_ms for a in deploys)
    for act in abilities:
        assert act.t_ms >= last_deploy_ms + BB_MICRO_AFTER_LAST_DEPLOY_MS, (act, last_deploy_ms)

    from builder_base.strategy import BB_CC_TOGGLES

    cc = [a for a in abilities if a.unit == "cannon_cart"]
    assert len(cc) == BB_CC_TOGGLES and len(cc) % 2 == 0
    gaps = [b.t_ms - a.t_ms for a, b in zip(cc, cc[1:])]
    expected_gaps = [BB_CC_MORTAR_HOLD_MS if i % 2 == 0 else BB_CC_WHEELS_ROLL_MS for i in range(len(cc) - 1)]
    assert gaps == expected_gaps
    assert [a.note.split()[2] for a in cc] == ["Mortar" if i % 2 == 0 else "Wheels" for i in range(len(cc))]
    assert plan.actions[-1].type == "end"


def _assert_zero_stacked_baby_dragons(plan, base) -> float | None:
    bd1 = [a for a in plan.actions if a.type == "deploy" and a.unit == "baby_dragon"]
    bd2 = [a for a in plan.actions if a.type == "deploy" and a.unit == "baby_dragon_2"]
    if not (bd1 and bd2):
        return None
    pos1, pos2 = bd1[0].pos, bd2[0].pos
    assert pos1 is not None and pos2 is not None
    side1, side2 = _side_from_note(bd1[0].note), _side_from_note(bd2[0].note)
    dist = math.dist(pos1, pos2)
    assert dist > 0.0, f"baby_dragon dan baby_dragon_2 menumpuk di {pos1}"
    if side1 is not None and side1 == side2:
        side_pts = [sp.pos for sp in base.spawn_points if sp.side.value.endswith(side1) or sp.side.name[:1] + sp.side.name.split("_")[1][:1] == side1]
        if len(side_pts) >= 2:
            max_span = max(math.dist(a, b) for a in side_pts for b in side_pts)
            if max_span >= BB_BABY_DRAGON_CAMP_GAP_REF:
                assert dist >= BB_BABY_DRAGON_CAMP_GAP_REF, (
                    f"Jarak baby_dragon satu sisi {dist:.1f} px < {BB_BABY_DRAGON_CAMP_GAP_REF} px "
                    f"(span sisi={max_span:.1f} px)"
                )
    return dist


def _assert_deploys_clear_of_red_zone_and_army_bar(
    image: np.ndarray,
    base,
    army: list[ArmySlot],
    plan,
) -> None:
    profile = ScreenProfile((image.shape[1], image.shape[0]))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    floor_res = _floor_geometry(hsv, profile)
    assert floor_res is not None
    _, playable, _, cave = floor_res
    red, hull = _red_boundary(hsv, playable, profile, cave=cave)
    assert hull is not None
    _, army_top = bottom_center(profile, 0, bb_config.BB_CAVE_ARMY_TOP)

    for act in plan.actions:
        if act.type != "deploy":
            continue
        assert act.pos is not None
        x, y = act.pos
        assert _is_safe_battlefield_point(act.pos, base.screen_size, army), (
            f"Deploy {act.unit} di {act.pos} menabrak batas layar / kartu bar pasukan"
        )
        assert y <= army_top, f"Deploy {act.unit} di {act.pos} masuk area bar pasukan (y>{army_top})"
        assert bool(playable[y, x]), f"Deploy {act.unit} di {act.pos} di luar lantai gua/hutan"
        assert not bool(red[y, x]), f"Deploy {act.unit} di {act.pos} jatuh di garis merah"
        signed_dist = cv2.pointPolygonTest(hull, act.pos, True)
        assert signed_dist < 0.0, (
            f"Deploy {act.unit} di {act.pos} masuk ke dalam amplop zona merah (dist={signed_dist:.1f})"
        )


@pytest.fixture(scope="module")
def bb_vision() -> BBVision:
    return BBVision()


@pytest.fixture(scope="module")
def clean_frames() -> dict[str, np.ndarray]:
    if not RAW_DIR.is_dir():
        pytest.skip("Folder raw pribadi bb_pro_live_2 tidak tersedia")
    return {fname: _load_raw(fname) for fname, _ in CLEAN_BASE_FILES}


# =====================================================================
# 1. Base #2 (75566ac9 MESTRE DO MAGOS): Alarm 04.00 Banner Guard + Recovery
# =====================================================================


@needs_raw
@pytest.mark.parametrize("size", [(2400, 1080), (1600, 720), (1200, 540)])
def test_mestre_do_magos_alarm_banner_detected_across_resolutions(size: tuple[int, int]):
    alarm_raw = _load_raw(ALARM_BANNER_FILE)
    frame = _resize(alarm_raw, size)
    profile = ScreenProfile(size)

    box = ng.detect_heads_up_banner(frame, profile)
    assert box is not None, f"Banner Alarm 04.00 gagal terdeteksi pada resolusi {size}"
    w, h = size
    assert box.w >= 0.55 * w
    assert 0.05 * h <= box.y <= 0.20 * h
    assert 0.12 * h <= box.h <= 0.42 * h


@needs_raw
def test_mestre_do_magos_banner_swiped_up_and_pipeline_recovers_to_complete(
    bb_vision: BBVision,
    tmp_path: Path,
):
    alarm_frame = _load_raw(ALARM_BANNER_FILE)
    clean_frame = _load_raw(ASHRAF_FILE)

    # 1) Verifikasi unit langsung clear_heads_up_banner: swipe ke atas, 0 tap tombol Tunda/Matikan.
    banner_box = ng.detect_heads_up_banner(alarm_frame)
    assert banner_box is not None
    direct_dev = FakeDevice([clean_frame])
    direct_clock = FakeClock()
    recovered_frame, cleared = ng.clear_heads_up_banner(
        direct_dev, alarm_frame, dry_run=False, sleep=direct_clock.sleep
    )
    assert cleared is True and recovered_frame is clean_frame
    assert direct_dev.taps == []
    sx1, sy1, sx2, sy2 = ng.swipe_dismiss_points(banner_box)
    assert direct_dev.swipes == [(sx1, sy1, sx2, sy2, ng.BANNER_SWIPE_DURATION_MS)]
    assert sx1 == sx2 and sy2 < banner_box.y

    # 2) Verifikasi E2E penuh run_bb_once: frame pertama ber-banner -> swipe ke atas -> frame bersih
    #    -> vision + swapper + strategy + executor + memory menuntaskan battle dengan sukses!
    e2e_dev = FakeDevice([alarm_frame, clean_frame])
    clock = FakeClock()
    memory = StrategyMemory(path=tmp_path / "memory.json")
    detector = ScriptedBBDetector(["bb_scouting"] * 200 + ["bb_result"])

    result = bbp.run_bb_once(
        e2e_dev,
        bb_vision,
        BBStrategy(use_llm=False, memory=memory),
        BBExecutor(debug_out=tmp_path, early_stop_poll_s=1.0),
        dry_run=False,
        debug_out=tmp_path,
        screen_detector=detector,
        max_stage=1,
        clock=clock,
        sleep=clock.sleep,
        memory=memory,
        outcome_reader=lambda frame, mode="builder": SimpleNamespace(stars=2, destruction_pct=61),
    )

    assert (result.status, result.exit_code, result.stages_played) == ("completed", 0, 1)
    assert e2e_dev.swipes == [(sx1, sy1, sx2, sy2, ng.BANNER_SWIPE_DURATION_MS)]
    # Tidak ada satu pun tap yang mendarat di dalam kartu notifikasi Alarm (Tunda / Matikan).
    for tx, ty in e2e_dev.taps:
        in_banner = (
            banner_box.x <= tx <= banner_box.x + banner_box.w
            and banner_box.y <= ty <= banner_box.y + banner_box.h
            and ty > ng.BANNER_SWIPE_MIN_END_Y + 80
        )
        # Catatan: titik dismiss popup swap (1200, 70) berada DI ATAS banner_box.y=95.
        assert not in_banner, f"Tap berbahaya mengenai area banner notifikasi: {(tx, ty)}"

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["banner_detected"] is True
    assert summary["banner_cleared"] is True
    assert summary["notification_banner"][0]["attempts"] == 1
    assert summary["stage_1_action_count"] > 0
    assert len(memory.episodes) == 1 and memory.episodes[0].score >= WIN_SCORE


# =====================================================================
# 2. 4 Base Bersih: Vision >=23/24 + Swapper + Strategy + Executor + Drift
# =====================================================================


@needs_raw
def test_four_clean_bases_zero_banner_fp_and_multi_level_defense_recall(
    bb_vision: BBVision,
    clean_frames: dict[str, np.ndarray],
):
    total_detected_core = 0
    for filename, player_name in CLEAN_BASE_FILES:
        frame = clean_frames[filename]
        for size in ((2400, 1080), (1600, 720), (1200, 540)):
            assert ng.detect_heads_up_banner(_resize(frame, size)) is None, (player_name, size)

        base = bb_vision.analyze_base(frame)
        assert base.zoom_ok is True, player_name
        assert base.hidden_bottom is True, player_name
        assert base.core_center is not None, player_name
        assert base.town_hall is not None and base.town_hall.label == "BuilderHall", player_name

        labels = {base.town_hall.label, *(d.label for d in base.defenses)}
        assert REQUIRED_CORE_BUILDINGS <= labels, f"{player_name} kurang bangunan inti: {labels}"

        count_this_base = 1 + len(base.defenses)
        assert count_this_base >= 5, f"{player_name} hanya mendeteksi {count_this_base}/6 bangunan"
        total_detected_core += min(6, count_this_base)

    assert total_detected_core >= 23, f"Total recall 4 base bersih {total_detected_core}/24 < 23/24"


@needs_raw
@pytest.mark.parametrize("filename,player_name", CLEAN_BASE_FILES, ids=[p for _, p in CLEAN_BASE_FILES])
def test_clean_base_full_dry_run_and_live_sim_e2e(
    bb_vision: BBVision,
    clean_frames: dict[str, np.ndarray],
    filename: str,
    player_name: str,
    tmp_path: Path,
):
    frame = clean_frames[filename]
    base = bb_vision.analyze_base(frame)
    army = bb_vision.detect_army(frame)
    assert len(army) == 5 and all(s.ready for s in army), (player_name, army)

    # Swap plan valid & dry-run tidak mengetuk layar.
    swap_plan = sw.plan_bb_swaps(base, army, stage=1)
    assert swap_plan.profile.recommended_style in ("air_heavy", "ground_heavy", "balanced")
    assert len(swap_plan.swaps) <= sw.BB_SWAP_MAX_PER_BATTLE

    # Rencana dengan army nyata + rencana eksplisit 2x baby_dragon pada base ini.
    strategy = BBStrategy(use_llm=False)
    plan_real = strategy.plan_stage(base, army, stage=1)
    _assert_cannon_cart_even_4_toggles_and_ability_timing(plan_real)
    _assert_zero_stacked_baby_dragons(plan_real, base)
    _assert_deploys_clear_of_red_zone_and_army_bar(frame, base, army, plan_real)

    two_bd_army = [
        ArmySlot("battle_machine", "hero", 1, (440, 974), ready=True),
        ArmySlot("boxer_giant", "troop", 1, (611, 974), ready=True),
        ArmySlot("cannon_cart", "troop", 1, (763, 974), ready=True),
        ArmySlot("baby_dragon", "troop", 1, (915, 974), ready=True),
        ArmySlot("baby_dragon_2", "troop", 1, (1067, 974), ready=True),
    ]
    plan_two_bd = strategy.plan_stage(base, two_bd_army, stage=1)
    bd_dist = _assert_zero_stacked_baby_dragons(plan_two_bd, base)
    assert bd_dist is not None and bd_dist > 0.0
    _assert_cannon_cart_even_4_toggles_and_ability_timing(plan_two_bd)
    _assert_deploys_clear_of_red_zone_and_army_bar(frame, base, two_bd_army, plan_two_bd)

    # 1) Full pipeline dry-run: 0 tap, menghasilkan bb_stage1_overlay_<id>.png berlabel unit.
    dry_dir = tmp_path / "dry"
    dry_dev = FakeDevice([frame])
    dry_clock = FakeClock()
    dry_res = bbp.run_bb_once(
        dry_dev,
        bb_vision,
        strategy,
        BBExecutor(debug_out=dry_dir, early_stop_poll_s=1.0),
        dry_run=True,
        debug_out=dry_dir,
        clock=dry_clock,
        sleep=dry_clock.sleep,
    )
    assert (dry_res.status, dry_res.exit_code, dry_res.stages_played) == ("completed", 0, 1)
    assert dry_dev.taps == [] and dry_dev.swipes == []
    overlays = list(dry_dir.glob("bb_stage1_overlay_*.png"))
    assert len(overlays) == 1 and overlays[0].is_file()
    overlay_img = cv2.imread(str(overlays[0]))
    assert overlay_img is not None and overlay_img.shape == frame.shape
    assert not np.array_equal(overlay_img, frame)
    # Area summary kanan atas (~y=0.23*h) berubah karena teks "Deploy: ... | CC toggles: 4".
    assert not np.array_equal(overlay_img[220:265, 2050:2395], frame[220:265, 2050:2395])

    # 2) BBExecutor live sim + drift protection di bawah latensi tap ADB lambat (0.45s/tap).
    live_dir = tmp_path / "live"
    live_dev = FakeDevice([frame])
    live_clock = FakeClock()
    cc_slot = next(s.slot_pos for s in army if s.name == "cannon_cart")
    cc_tap_times: list[float] = []
    orig_tap = live_dev.tap

    def slow_tap(x: int, y: int) -> None:
        if (x, y) == cc_slot:
            cc_tap_times.append(live_clock.now)
        orig_tap(x, y)
        live_clock.now += 0.45

    live_dev.tap = slow_tap  # type: ignore[method-assign]
    executed = BBExecutor(debug_out=live_dir, early_stop_poll_s=1.0).execute(
        plan_real,
        army,
        live_dev,
        dry_run=False,
        stage=1,
        frame=frame,
        should_stop_fn=lambda: False,
        clock=live_clock,
        sleep=live_clock.sleep,
    )
    assert executed > 0 and len(live_dev.taps) > 0
    from builder_base.strategy import BB_CC_TOGGLES

    # 1x pilih kartu saat deploy + BB_CC_TOGGLES toggle ability pada slot cannon_cart.
    assert len(cc_tap_times) == 1 + BB_CC_TOGGLES
    # Jeda antar toggle Mortar->Wheels (9.0s) dan Wheels->Mortar (6.0s) terjaga walau tap lambat!
    assert cc_tap_times[2] - cc_tap_times[1] >= BB_CC_MORTAR_HOLD_MS / 1000.0 - 1e-6
    assert cc_tap_times[3] - cc_tap_times[2] >= BB_CC_WHEELS_ROLL_MS / 1000.0 - 1e-6
    assert cc_tap_times[4] - cc_tap_times[3] >= BB_CC_MORTAR_HOLD_MS / 1000.0 - 1e-6


# =====================================================================
# 3. StrategyMemory: Kalibrasi Skor BB 1-Stage (PROVEN / MIXED / AVOID)
# =====================================================================


def test_strategy_memory_bb_stage1_outcomes_proven_mixed_and_avoid(tmp_path: Path):
    mem_path = tmp_path / "bb_memory.json"
    memory = StrategyMemory(path=mem_path)

    base = sample_base()
    army = [
        ArmySlot("battle_machine", "hero", 1, (440, 974), ready=True),
        ArmySlot("boxer_giant", "troop", 1, (611, 974), ready=True),
        ArmySlot("cannon_cart", "troop", 1, (763, 974), ready=True),
        ArmySlot("baby_dragon", "troop", 1, (915, 974), ready=True),
        ArmySlot("baby_dragon_2", "troop", 1, (1067, 974), ready=True),
    ]
    plan = BBStrategy(use_llm=False).plan_stage(base, army, stage=1)

    # 1) 2★ 61% -> score >= 0.65 (PROVEN, BUKAN AVOID!)
    ep_proven = memory.record_episode(
        mode="builder", base=base, army=army, plan=plan,
        stars=2, destruction_pct=61, stage=1, stages_played=1,
    )
    assert ep_proven is not None
    assert ep_proven.score == score_episode("builder", 2, 61, stages_played=1)
    assert ep_proven.score >= WIN_SCORE
    assert ep_proven.lesson.startswith("PROVEN:")
    assert "AVOID" not in ep_proven.lesson

    # 2) 1★ 60% -> MIXED (0.45 < score < 0.65, BUKAN AVOID!)
    ep_mixed = memory.record_episode(
        mode="builder", base=base, army=army, plan=plan,
        stars=1, destruction_pct=60, stage=1, stages_played=1,
    )
    assert ep_mixed is not None
    assert AVOID_SCORE < ep_mixed.score < WIN_SCORE
    assert ep_mixed.lesson.startswith("MIXED:")
    assert "AVOID" not in ep_mixed.lesson

    # 3) 0★ 29% -> AVOID (score <= 0.45)
    ep_avoid = memory.record_episode(
        mode="builder", base=base, army=army, plan=plan,
        stars=0, destruction_pct=29, stage=1, stages_played=1,
    )
    assert ep_avoid is not None
    assert ep_avoid.score <= AVOID_SCORE
    assert ep_avoid.lesson.startswith("AVOID:")

    recall = memory.recall_for_prompt("builder", base, army, stage=1)
    assert "MENANG: PROVEN:" in recall
    assert "HINDARI: AVOID:" in recall


# =====================================================================
# 4. Ashraf (67611266): Full Replay + Simpan Overlay Review Supervisor
# =====================================================================


@needs_raw
def test_ashraf_e2e_replay_separates_baby_dragons_and_saves_review_overlay(
    bb_vision: BBVision,
    tmp_path: Path,
):
    ashraf_frame = _load_raw(ASHRAF_FILE)
    memory = StrategyMemory(path=tmp_path / "ashraf_mem.json")
    strategy = BBStrategy(use_llm=False, memory=memory)
    executor = BBExecutor(debug_out=tmp_path, early_stop_poll_s=1.0)
    clock = FakeClock()

    # 1) Replay E2E dry-run untuk overlay murni 2x baby_dragon + label unit T63.
    dry_dev = FakeDevice([ashraf_frame])
    dry_res = bbp.run_bb_once(
        dry_dev,
        bb_vision,
        strategy,
        executor,
        dry_run=True,
        debug_out=tmp_path,
        clock=clock,
        sleep=clock.sleep,
        memory=memory,
    )
    assert (dry_res.status, dry_res.exit_code, dry_res.stages_played) == ("completed", 0, 1)
    assert dry_dev.taps == [] and dry_res.stage_1_plan is not None

    base = bb_vision.analyze_base(ashraf_frame)
    army = bb_vision.detect_army(ashraf_frame)
    assert [s.name for s in army] == [
        "battle_machine",
        "boxer_giant",
        "cannon_cart",
        "baby_dragon",
        "baby_dragon_2",
    ]
    bd_dist = _assert_zero_stacked_baby_dragons(dry_res.stage_1_plan, base)
    assert bd_dist is not None and bd_dist >= BB_BABY_DRAGON_CAMP_GAP_REF
    _assert_cannon_cart_even_4_toggles_and_ability_timing(dry_res.stage_1_plan)
    _assert_deploys_clear_of_red_zone_and_army_bar(ashraf_frame, base, army, dry_res.stage_1_plan)

    summary = json.loads(dry_res.summary_path.read_text(encoding="utf-8"))
    cycle_overlay = Path(summary["stage_1_overlay"])
    assert cycle_overlay.is_file()

    # Simpan salinan ke folder gitignored debug_out/t61_review/e2e_ashraf_after_wave15.png.
    REVIEW_OVERLAY_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cycle_overlay, REVIEW_OVERLAY_PATH)
    assert REVIEW_OVERLAY_PATH.is_file()
    saved_overlay = cv2.imread(str(REVIEW_OVERLAY_PATH))
    assert saved_overlay is not None and saved_overlay.shape == (1080, 2400, 3)
    assert not np.array_equal(saved_overlay, ashraf_frame)

    # 2) Replay live-sim dengan rekaman StrategyMemory untuk 3 skenario skor (2★ 61%, 1★ 60%, 0★ 29%).
    for idx, (stars, pct, expected_tag) in enumerate(
        [(2, 61, "PROVEN:"), (1, 60, "MIXED:"), (0, 29, "AVOID:")], start=1
    ):
        run_dir = tmp_path / f"sim_{idx}"
        sim_dev = FakeDevice([ashraf_frame])
        sim_clock = FakeClock()
        sim_res = bbp.run_bb_once(
            sim_dev,
            bb_vision,
            strategy,
            BBExecutor(debug_out=run_dir, early_stop_poll_s=1.0),
            dry_run=False,
            debug_out=run_dir,
            screen_detector=ScriptedBBDetector(["bb_scouting"] * 200 + ["bb_result"]),
            max_stage=1,
            clock=sim_clock,
            sleep=sim_clock.sleep,
            memory=memory,
            outcome_reader=lambda f, mode="builder", s=stars, p=pct: SimpleNamespace(
                stars=s, destruction_pct=p
            ),
        )
        assert sim_res.status == "completed"
        assert memory.episodes[-1].lesson.startswith(expected_tag)
