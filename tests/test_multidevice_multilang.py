"""T61: Multi-Device (5 resolusi + notch + layar redup) & Bebas-Bahasa (Zero-OCR Proof).

Seluruh test di file ini CI-safe menggunakan fixture repo di ``tests/fixtures/`` (ditambah
test opsional ``BBScreenStateDetector`` pada capture BB lokal yang otomatis ``skip`` bersih
bila folder gitignored tidak tersedia di CI). Tidak ada gambar sintetis pengganti fixture
dan tidak ada koneksi / tap ke HP (``FakeDevice``).
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from builder_base import swapper as sw
from builder_base.boundary import outer_grass_spawns
from builder_base.executor import BBExecutor, _is_safe_battlefield_point
from builder_base.notification_guard import detect_heads_up_banner
from builder_base.screen_state import BBScreenStateDetector
from builder_base.vision import BBVision
from core.contracts import Action, ArmySlot, BattlePlan, Corner, ScreenProfile, Side
from core.fakes import FakeDevice
from vision import Vision, config as hv_config
from vision.result_outcome import BattleOutcome, read_battle_outcome
from vision.result_screen import ResultScreenDetector, top_center
from vision.tools.auto_army import bottom_center
from vision.tools.crop_templates import read_image

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
HV_BASE_NAMES = ("base_001.png", "base_005.png", "base_006.png")
HV_RESULT_SPECS = (
    ("result_victory_001.jpg", BattleOutcome(3, 100)),
    ("result_victory_002.jpg", BattleOutcome(2, 72)),
    ("result_defeat_001.jpg", BattleOutcome(0, 0)),
)

# 5 profil resolusi standar + 1 profil notch kiri (insets=(60, 0, 0, 0)).
PROFILES_5: tuple[ScreenProfile, ...] = (
    ScreenProfile((2400, 1080), name="20_9_fhd"),
    ScreenProfile((2340, 1080), name="19_5_9_fhd"),
    ScreenProfile((1920, 1080), name="16_9_fhd"),
    ScreenProfile((1600, 720), name="20_9_hd"),
    ScreenProfile((1200, 540), name="20_9_half"),
)
NOTCH_PROFILE = ScreenProfile((2400, 1080), insets=(60, 0, 0, 0), name="20_9_notch_left")
ALL_PROFILES: tuple[ScreenProfile, ...] = (*PROFILES_5, NOTCH_PROFILE)


def _resolve_bb_captures_dir() -> Path | None:
    env_dir = os.environ.get("COCBOT_BB_CAPTURES_DIR") or os.environ.get("BB_CAPTURES_DIR")
    if env_dir:
        candidate = Path(env_dir)
        return candidate if candidate.is_dir() else None
    repo_root = Path(__file__).resolve().parents[1]
    candidates = [
        repo_root.parent / "integration" / "debug_out" / "user_uploads" / "bb_captures",
        repo_root / "debug_out" / "user_uploads" / "bb_captures",
        Path(r"D:\Orca-Project\Clash-of-Clans-AutoPilot\integration\debug_out\user_uploads\bb_captures"),
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


BB_CAPTURES_DIR = _resolve_bb_captures_dir()


# ---------- Helpers ----------


@pytest.fixture(scope="module")
def hv_bases() -> dict[str, np.ndarray]:
    loaded: dict[str, np.ndarray] = {}
    for name in HV_BASE_NAMES:
        path = FIXTURES_DIR / "bases" / name
        img = read_image(path)
        assert img is not None, f"Fixture tidak terbaca: {path}"
        loaded[name] = img
    return loaded


@pytest.fixture(scope="module")
def hv_results() -> dict[str, np.ndarray]:
    loaded: dict[str, np.ndarray] = {}
    for name, _ in HV_RESULT_SPECS:
        path = FIXTURES_DIR / "results" / name
        img = read_image(path)
        assert img is not None, f"Fixture tidak terbaca: {path}"
        loaded[name] = img
    return loaded


@pytest.fixture(scope="module")
def hv_vision() -> Vision:
    return Vision()


@pytest.fixture(scope="module")
def bb_vision() -> BBVision:
    return BBVision()


@pytest.fixture(scope="module")
def swap_templates() -> tuple[dict, dict[str, np.ndarray]]:
    manifest = sw.load_swap_manifest()
    assert manifest is not None and manifest.get("approved") is True
    templates: dict[str, np.ndarray] = {}
    for unit, rel in manifest["targets"].items():
        tpl = cv2.imread(str(sw.BB_SWAP_TEMPLATE_DIR / rel))
        assert tpl is not None, f"Template swap hilang: {rel}"
        templates[unit] = tpl
    return manifest, templates


def adapt_viewport(source_20_9: np.ndarray, profile: ScreenProfile) -> np.ndarray:
    """Adaptasi viewport nyata 20:9 ke ``profile`` tanpa meregangkan aspek rasio UI.

    Skala dihitung dari tinggi area aman ``safe_h = h - top - bottom``, lalu lebar area
    aman ``safe_w = w - left - right`` diambil simetris dari tengah (aproksimasi viewport
    rasio lebih sempit seperti 19.5:9 / 16:9 / area aman notch) dan ditempatkan pada offset
    ``insets`` (area cutout tetap hitam ``0``).
    """
    target_w, target_h = profile.screen_size
    left, top, right, bottom = profile.insets
    safe_w = target_w - left - right
    safe_h = target_h - top - bottom
    src_h, src_w = source_20_9.shape[:2]

    scaled_w = max(safe_w, round(src_w * (safe_h / src_h)))
    if (scaled_w, safe_h) == (src_w, src_h):
        scaled = source_20_9
    else:
        interp = cv2.INTER_CUBIC if safe_h > src_h else cv2.INTER_AREA
        scaled = cv2.resize(source_20_9, (scaled_w, safe_h), interpolation=interp)

    margin_x = (scaled_w - safe_w) // 2
    cropped = scaled[:, margin_x : margin_x + safe_w]
    if profile.insets == (0, 0, 0, 0):
        return cropped.copy()

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    canvas[top : top + safe_h, left : left + safe_w] = cropped
    return canvas


def dim_frame(image: np.ndarray, factor: float) -> np.ndarray:
    if factor == 1.0:
        return image
    return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def _fill_solid_gray(
    image: np.ndarray,
    p0: tuple[int, int],
    p1: tuple[int, int],
    rng: np.random.Generator,
) -> None:
    h, w = image.shape[:2]
    x0, x1 = sorted((max(0, min(w, p0[0])), max(0, min(w, p1[0]))))
    y0, y1 = sorted((max(0, min(h, p0[1])), max(0, min(h, p1[1]))))
    if x1 > x0 and y1 > y0:
        shade = int(rng.integers(32, 96))
        image[y0:y1, x0:x1] = (shade, shade, shade)


def mask_hv_scouting_indonesian_text(image: np.ndarray, *, seed: int = 42) -> np.ndarray:
    """Tutup seluruh teks UI Bahasa Indonesia pada screenshot scouting Home Village."""
    masked = image.copy()
    rng = np.random.default_rng(seed)
    prof = ScreenProfile((masked.shape[1], masked.shape[0]))

    # 1) Nama pemain/klan kiri atas & label "Rampasan Tersedia:" (di atas digit gold y=132).
    _fill_solid_gray(
        masked,
        prof.to_screen((170, 15), Corner.TOP_LEFT),
        prof.to_screen((460, 128), Corner.TOP_LEFT),
        rng,
    )
    # 2) Area bar resource milik sendiri di kanan atas.
    _fill_solid_gray(
        masked,
        prof.to_screen((1860, 15), Corner.TOP_RIGHT),
        prof.to_screen((2350, 245), Corner.TOP_RIGHT),
        rng,
    )
    # 3) Judul countdown tengah atas "Pertempuran dimulai dalam:".
    _fill_solid_gray(
        masked,
        top_center(prof, 1005, 14),
        top_center(prof, 1395, 47),
        rng,
    )
    # 4) Kiri bawah: teks tombol "Akhiri Serangan", "Tentara Terpacu", "Pahlawan Dipacu".
    for rx0, ry0, rx1, ry1 in (
        (150, 792, 305, 858),
        (470, 788, 658, 862),
        (785, 788, 968, 862),
    ):
        _fill_solid_gray(
            masked,
            prof.to_screen((rx0, ry0), Corner.BOTTOM_LEFT),
            prof.to_screen((rx1, ry1), Corner.BOTTOM_LEFT),
            rng,
        )
    # 5) Kanan bawah: teks "Berikutnya" pada tombol oranye (di atas angka biaya).
    _fill_solid_gray(
        masked,
        prof.to_screen((2072, 708), Corner.BOTTOM_RIGHT),
        prof.to_screen((2288, 758), Corner.BOTTOM_RIGHT),
        rng,
    )
    return masked


def mask_hv_result_indonesian_text(image: np.ndarray, *, seed: int = 42) -> np.ndarray:
    """Tutup seluruh teks Bahasa Indonesia pada layar hasil battle Home Village."""
    masked = image.copy()
    rng = np.random.default_rng(seed)
    prof = ScreenProfile((masked.shape[1], masked.shape[0]))

    # Nama pemain/klan kiri atas & panel resource kanan atas.
    _fill_solid_gray(
        masked,
        prof.to_screen((170, 15), Corner.TOP_LEFT),
        prof.to_screen((470, 128), Corner.TOP_LEFT),
        rng,
    )
    _fill_solid_gray(
        masked,
        prof.to_screen((1850, 15), Corner.TOP_RIGHT),
        prof.to_screen((2350, 245), Corner.TOP_RIGHT),
        rng,
    )
    # Label "Total kerusakan:", pita judul "MENANG"/"KALAH", "Mendapat:",
    # "BONUS ...", dan "Peleton yang dikerahkan:".
    for rx0, ry0, rx1, ry1 in (
        (1075, 117, 1325, 141),
        (1035, 280, 1365, 355),
        (1090, 420, 1310, 458),
        (1555, 465, 1805, 515),
        (1020, 695, 1380, 732),
    ):
        _fill_solid_gray(masked, top_center(prof, rx0, ry0), top_center(prof, rx1, ry1), rng)

    # Teks "Ke Beranda" di tengah tombol hijau (menyisakan warna & bentuk tombol hijau).
    _fill_solid_gray(
        masked,
        bottom_center(prof, 1110, 916),
        bottom_center(prof, 1290, 944),
        rng,
    )
    return masked


def mask_bb_indonesian_text(image: np.ndarray, state_hint: str, *, seed: int = 42) -> np.ndarray:
    """Tutup seluruh teks Bahasa Indonesia pada tangkapan layar UI Builder Base."""
    masked = image.copy()
    rng = np.random.default_rng(seed)
    prof = ScreenProfile((masked.shape[1], masked.shape[0]))

    # Nama pemain/klan kiri atas & bar resource kanan atas.
    _fill_solid_gray(
        masked,
        prof.to_screen((160, 15), Corner.TOP_LEFT),
        prof.to_screen((520, 130), Corner.TOP_LEFT),
        rng,
    )
    _fill_solid_gray(
        masked,
        prof.to_screen((1850, 15), Corner.TOP_RIGHT),
        prof.to_screen((2350, 245), Corner.TOP_RIGHT),
        rng,
    )

    if state_hint == "bb_home":
        # Teks "Tempur!" di bawah ikon kapak tombol kuning & teks "Toko" kanan bawah.
        _fill_solid_gray(
            masked,
            prof.to_screen((125, 1000), Corner.BOTTOM_LEFT),
            prof.to_screen((310, 1055), Corner.BOTTOM_LEFT),
            rng,
        )
        _fill_solid_gray(
            masked,
            prof.to_screen((2080, 1000), Corner.BOTTOM_RIGHT),
            prof.to_screen((2280, 1055), Corner.BOTTOM_RIGHT),
            rng,
        )
    elif state_hint == "bb_attack_menu":
        # Judul modal "Mulai Serangan" & teks tombol hijau "Cari Sekarang!".
        _fill_solid_gray(masked, top_center(prof, 720, 150), top_center(prof, 1650, 255), rng)
        _fill_solid_gray(masked, top_center(prof, 1500, 680), top_center(prof, 1830, 745), rng)
    elif state_hint in ("bb_scouting", "bb_stage_2_scouting"):
        # Judul countdown atas, teks putih di dalam pil merah "Akhiri Serangan", dan badge boost.
        _fill_solid_gray(masked, top_center(prof, 900, 10), top_center(prof, 1500, 110), rng)
        _fill_solid_gray(
            masked,
            prof.to_screen((150, 736), Corner.BOTTOM_LEFT),
            prof.to_screen((310, 764), Corner.BOTTOM_LEFT),
            rng,
        )
        _fill_solid_gray(
            masked,
            prof.to_screen((440, 775), Corner.BOTTOM_LEFT),
            prof.to_screen((990, 865), Corner.BOTTOM_LEFT),
            rng,
        )
    elif state_hint == "bb_result":
        # Judul hasil atas, label "Total Kerusakan", dan teks tombol hijau "Ke Beranda".
        _fill_solid_gray(masked, top_center(prof, 950, 55), top_center(prof, 1450, 130), rng)
        _fill_solid_gray(masked, top_center(prof, 980, 385), top_center(prof, 1420, 432), rng)
        _fill_solid_gray(
            masked,
            bottom_center(prof, 1110, 900),
            bottom_center(prof, 1290, 928),
            rng,
        )
    return masked


# =====================================================================
# 1. Matrix Multi-Device (5 profil layar + notch + redup 0.65x)
# =====================================================================


@pytest.mark.parametrize("profile", ALL_PROFILES, ids=lambda p: p.name)
def test_screen_profile_to_screen_and_template_scales_proportional_in_bounds(profile: ScreenProfile):
    w, h = profile.screen_size
    left, top, right, bottom = profile.insets
    expected_scale = (h - top - bottom) / 1080.0
    assert profile.scale == pytest.approx(expected_scale)

    scales = profile.template_scales()
    assert len(scales) == len(profile.template_scale_factors)
    assert scales == sorted(scales)
    for factor, sc in zip(sorted(profile.template_scale_factors), scales):
        assert sc == pytest.approx(expected_scale * factor)
        assert sc > 0.0

    # Titik referensi penting UI (4 sudut + pusat) harus selalu di dalam area aman layar
    # dan berjarak proporsional dari sudut jangkarnya tanpa terdistorsi rasio lebar layar.
    ref_anchors = (
        ((217, 965), Corner.BOTTOM_LEFT),    # tombol Tempur kiri bawah
        ((2140, 780), Corner.BOTTOM_RIGHT),  # tombol Berikutnya kanan bawah
        ((220, 150), Corner.TOP_LEFT),       # panel loot kiri atas
        ((2180, 95), Corner.TOP_RIGHT),      # bar resource kanan atas
        ((1200, 932), None),                 # nearest_corner default
    )
    for ref_pt, corner in ref_anchors:
        sx, sy = profile.to_screen(ref_pt, corner)
        assert left <= sx < w - right, (profile, ref_pt, (sx, sy))
        assert top <= sy < h - bottom, (profile, ref_pt, (sx, sy))

        resolved_corner = corner or profile.nearest_corner(ref_pt)
        if resolved_corner in (Corner.TOP_LEFT, Corner.BOTTOM_LEFT):
            assert sx == round(left + ref_pt[0] * profile.scale)
        else:
            assert sx == round(w - right - (2400 - ref_pt[0]) * profile.scale)
        if resolved_corner in (Corner.TOP_LEFT, Corner.TOP_RIGHT):
            assert sy == round(top + ref_pt[1] * profile.scale)
        else:
            assert sy == round(h - bottom - (1080 - ref_pt[1]) * profile.scale)

    tc_x, tc_y = top_center(profile, 1200, 90)
    bc_x, bc_y = bottom_center(profile, 1200, 932)
    safe_mid_x = round((left + w - right) / 2.0)
    assert abs(tc_x - safe_mid_x) <= 1 and left <= tc_x < w - right and top <= tc_y < h - bottom
    assert abs(bc_x - safe_mid_x) <= 1 and left <= bc_x < w - right and top <= bc_y < h - bottom


@pytest.mark.parametrize("res_name,expected", HV_RESULT_SPECS, ids=[s[0] for s in HV_RESULT_SPECS])
@pytest.mark.parametrize("profile", ALL_PROFILES, ids=lambda p: p.name)
@pytest.mark.parametrize("brightness", [1.0, 0.65], ids=["bright_1.0x", "dim_0.65x"])
def test_hv_result_detector_and_outcome_across_profiles_and_dimming(
    hv_results: dict[str, np.ndarray],
    res_name: str,
    expected: BattleOutcome,
    profile: ScreenProfile,
    brightness: float,
):
    frame = dim_frame(adapt_viewport(hv_results[res_name], profile), brightness)
    detector = ResultScreenDetector(profile=profile)

    assert detector.is_result_screen(frame) is True
    pos = detector.return_home_button_pos(frame)
    assert pos is not None
    gx0, gy0, gx1, gy1 = ResultScreenDetector.green_button_region(profile)
    assert gx0 <= pos[0] <= gx1 and gy0 <= pos[1] <= gy1, (res_name, profile, pos, (gx0, gy0, gx1, gy1))

    outcome = read_battle_outcome(frame, mode="home", profile=profile)
    assert outcome == expected


@pytest.mark.parametrize("fixture_kind,fixture_name", [
    *[("base", n) for n in HV_BASE_NAMES],
    *[("result", n) for n, _ in HV_RESULT_SPECS],
])
@pytest.mark.parametrize("profile", ALL_PROFILES, ids=lambda p: p.name)
@pytest.mark.parametrize("brightness", [1.0, 0.65], ids=["bright_1.0x", "dim_0.65x"])
def test_heads_up_banner_zero_fp_across_all_profiles_and_dimming(
    hv_bases: dict[str, np.ndarray],
    hv_results: dict[str, np.ndarray],
    fixture_kind: str,
    fixture_name: str,
    profile: ScreenProfile,
    brightness: float,
):
    source = hv_bases[fixture_name] if fixture_kind == "base" else hv_results[fixture_name]
    frame = dim_frame(adapt_viewport(source, profile), brightness)
    assert detect_heads_up_banner(frame, profile) is None


@pytest.mark.parametrize("base_name", HV_BASE_NAMES)
@pytest.mark.parametrize("profile", ALL_PROFILES, ids=lambda p: p.name)
def test_bb_vision_and_swap_popup_zero_fp_on_hv_multires(
    hv_bases: dict[str, np.ndarray],
    swap_templates: tuple[dict, dict[str, np.ndarray]],
    base_name: str,
    profile: ScreenProfile,
):
    frame = adapt_viewport(hv_bases[base_name], profile)
    vision = BBVision(profile=profile)
    analysis = vision.analyze_base(frame)
    assert analysis.town_hall is None
    assert analysis.defenses == []

    manifest, templates = swap_templates
    region = sw._ref_rect(profile, manifest["popup_region"])
    for unit, tpl in templates.items():
        score, _ = sw.match_in_region(frame, tpl, region, profile)
        assert score < sw.BB_SWAP_MATCH_THRESHOLD, f"Swap popup FP {unit}={score:.3f} pada {base_name}@{profile.name}"


@pytest.mark.parametrize("profile", ALL_PROFILES, ids=lambda p: p.name)
def test_outer_grass_spawns_and_bb_executor_safe_bounds_across_profiles(
    profile: ScreenProfile,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    w, h = profile.screen_size
    left, top, right, bottom = profile.insets

    spawns = outer_grass_spawns(profile)
    assert {sp.side for sp in spawns} == set(Side)
    assert len(spawns) >= 12

    army = [
        ArmySlot("battle_machine", "hero", 1, bottom_center(profile, 440, 974), ready=True),
        ArmySlot("boxer_giant", "troop", 1, bottom_center(profile, 611, 974), ready=True),
        ArmySlot("cannon_cart", "troop", 1, bottom_center(profile, 763, 974), ready=True),
        ArmySlot("baby_dragon", "troop", 1, bottom_center(profile, 915, 974), ready=True),
    ]

    for sp in spawns:
        assert left <= sp.pos[0] < w - right
        assert top <= sp.pos[1] < h - bottom
        assert _is_safe_battlefield_point(sp.pos, (w, h), army) is True

    # Titik di luar layar maupun di atas kartu pasukan wajib ditolak & dilewati BBExecutor live.
    card_overlap_pt = army[1].slot_pos
    assert _is_safe_battlefield_point((-1, h // 2), (w, h), army) is False
    assert _is_safe_battlefield_point((w, h // 2), (w, h), army) is False
    assert _is_safe_battlefield_point(card_overlap_pt, (w, h), army) is False

    safe_pt = spawns[0].pos
    plan = BattlePlan([
        Action(0, "deploy", "boxer_giant", (-5, 200), count=1),
        Action(100, "deploy", "cannon_cart", card_overlap_pt, count=1),
        Action(200, "deploy", "baby_dragon", safe_pt, count=1),
        Action(200, "end"),
    ])
    device = FakeDevice(screen_size=(w, h))
    with caplog.at_level(logging.WARNING, logger="builder_base.executor"):
        executed = BBExecutor(debug_out=tmp_path).execute(
            plan, army, device, dry_run=False, sleep=lambda _: None
        )

    assert executed == 1
    assert device.taps == [army[3].slot_pos, safe_pt]
    assert caplog.text.lower().count("skipping unsafe deploy target") == 2


# =====================================================================
# 2. Matrix Bebas-Bahasa (Text-Masked / Zero-OCR Proof)
# =====================================================================


@pytest.mark.parametrize("base_name", HV_BASE_NAMES)
@pytest.mark.parametrize("seed", [11, 42])
def test_hv_vision_zero_ocr_with_all_indonesian_ui_text_masked(
    hv_bases: dict[str, np.ndarray],
    hv_vision: Vision,
    base_name: str,
    seed: int,
):
    orig = hv_bases[base_name]
    masked = mask_hv_scouting_indonesian_text(orig, seed=seed)
    assert not np.array_equal(masked, orig)

    base_orig = hv_vision.analyze_base(orig)
    army_orig = hv_vision.detect_army(orig)

    base_masked = hv_vision.analyze_base(masked)
    army_masked = hv_vision.detect_army(masked)

    assert base_masked.zoom_ok is True
    assert base_masked.hidden_bottom == base_orig.hidden_bottom
    assert base_masked.loot == base_orig.loot

    # Bangunan utama (TownHall + seluruh AirDefense) tetap terdeteksi di lokasi fisik yang sama.
    assert base_orig.town_hall is not None and base_masked.town_hall is not None
    assert base_masked.town_hall.label == base_orig.town_hall.label
    assert math.dist(base_masked.town_hall.bbox.center, base_orig.town_hall.bbox.center) <= 20.0

    assert [d.label for d in base_masked.defenses] == [d.label for d in base_orig.defenses]
    for det_m in base_masked.defenses:
        assert any(
            det_o.label == det_m.label and math.dist(det_o.bbox.center, det_m.bbox.center) <= 20.0
            for det_o in base_orig.defenses
        ), f"Defense bergeser saat teks ditutupi: {det_m}"

    # Spawn points & army slots tetap konsisten tanpa membaca teks apa pun.
    assert len(base_masked.spawn_points) >= 10
    assert abs(len(base_masked.spawn_points) - len(base_orig.spawn_points)) <= 2
    assert {sp.side for sp in base_masked.spawn_points} == {sp.side for sp in base_orig.spawn_points}
    assert army_masked == army_orig


@pytest.mark.parametrize("res_name,expected", HV_RESULT_SPECS, ids=[s[0] for s in HV_RESULT_SPECS])
@pytest.mark.parametrize("seed", [11, 42])
def test_hv_result_detector_and_outcome_zero_ocr_with_all_text_masked(
    hv_results: dict[str, np.ndarray],
    res_name: str,
    expected: BattleOutcome,
    seed: int,
):
    orig = hv_results[res_name]
    masked = mask_hv_result_indonesian_text(orig, seed=seed)
    assert not np.array_equal(masked, orig)

    detector = ResultScreenDetector()
    assert detector.is_result_screen(masked) is True
    pos = detector.return_home_button_pos(masked)
    assert pos is not None

    prof = ScreenProfile((masked.shape[1], masked.shape[0]))
    gx0, gy0, gx1, gy1 = ResultScreenDetector.green_button_region(prof)
    assert gx0 <= pos[0] <= gx1 and gy0 <= pos[1] <= gy1

    assert read_battle_outcome(masked, mode="home") == expected


@pytest.mark.skipif(
    BB_CAPTURES_DIR is None,
    reason="capture BB lokal tidak tersedia di mesin ini (aman di-skip pada CI)",
)
@pytest.mark.parametrize(
    "filename,expected_state,expected_outcome",
    [
        ("bb_home_001.png", "bb_home", None),
        ("bb_attack_menu_001.png", "bb_attack_menu", None),
        ("bb_stage1_scouting_002.jpg", "bb_scouting", None),
        ("bb_stage2_scouting_001.jpg", "bb_stage_2_scouting", None),
        ("bb_result_stage1_001.jpg", "bb_result", BattleOutcome(2, 56)),
        ("bb_result_stage2_001.jpg", "bb_result", BattleOutcome(3, 124)),
    ],
)
@pytest.mark.parametrize("seed", [11, 42])
def test_bb_screen_state_detector_zero_ocr_with_all_indonesian_text_masked(
    bb_vision: BBVision,
    filename: str,
    expected_state: str,
    expected_outcome: BattleOutcome | None,
    seed: int,
):
    assert BB_CAPTURES_DIR is not None
    path = BB_CAPTURES_DIR / filename
    if not path.is_file():
        pytest.skip(f"Capture BB opsional tidak ditemukan: {filename}")

    orig = read_image(path)
    masked = mask_bb_indonesian_text(orig, expected_state, seed=seed)
    assert not np.array_equal(masked, orig)

    detector = BBScreenStateDetector()
    obs = detector.classify(
        masked,
        scouting_army_fn=lambda im: any(s.ready for s in bb_vision.detect_army(im)),
    )
    assert obs.state == expected_state
    if expected_state == "bb_scouting":
        assert obs.stage == 1 and obs.action_pos is None
    elif expected_state == "bb_stage_2_scouting":
        assert obs.stage == 2 and obs.action_pos is None
    else:
        assert obs.action_pos is not None and obs.stage is None

    if expected_outcome is not None:
        assert detector.is_result_screen(masked) is True
        assert read_battle_outcome(masked, mode="builder") == expected_outcome
