"""Test safe-zone mask HUD, note deterministik, lightning ke Air Defense (T11)."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import re

import pytest

from core.contracts import BBox, Corner, Detection, Side, SpawnPoint
from core.fakes import sample_army, sample_base
from strategy import LLMStrategy, config, rule_based_plan
from strategy.geometry import usable_spawn_points
from strategy.hud import SafeZone, hud_hit, hud_rects
from strategy.parse import parse_plan
from strategy.prompt import build_messages


@pytest.fixture(autouse=True)
def hermetic_env(monkeypatch):
    monkeypatch.setattr(config, "ENV_FILES", ())
    for k in (config.ENV_BASE_URL, config.ENV_API_KEY, config.ENV_MODEL, config.ENV_TIMEOUT,
              config.ENV_REASONING_EFFORT):
        monkeypatch.delenv(k, raising=False)


def plan_json(actions, reasoning="tes"):
    return json.dumps({"reasoning": reasoning, "actions": actions})


def on_line(p, a, b, tol=2.5):
    """Jarak tegak lurus p ke garis tak hingga lewat a-b."""
    (ax, ay), (bx, by) = a, b
    return abs((bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)) / math.hypot(bx - ax, by - ay) <= tol


def line_base(side, pts):
    """sample_base dengan satu sisi berisi spawn `pts` (urut sepanjang sisi) + sisi lain bawaan."""
    b = sample_base(hidden_bottom=False)
    others = [sp for sp in b.spawn_points if sp.side != side]
    spawns = [SpawnPoint(100 + i, p, side) for i, p in enumerate(pts)] + others
    return dataclasses.replace(b, spawn_points=spawns)


# ---------- Rect mask relatif sudut ----------

def rects_of(size):
    return {r.name: r.rect for r in hud_rects(size)}


def test_mask_reference_equals_config():
    got = rects_of((2400, 1080))
    for name, ref, _ in config.HUD_MASK_REF:
        assert got[name] == ref


@pytest.mark.parametrize("w", [2340, 1920])
def test_mask_anchored_to_corners_on_other_widths(w):
    ref, got = rects_of((2400, 1080)), rects_of((w, 1080))
    dx = w - 2400
    assert got["loot_panel"] == ref["loot_panel"]  # kiri-atas: tidak bergeser
    assert got["end_battle_boost"] == ref["end_battle_boost"]
    x0, y0, x1, y1 = ref["resource_panel"]
    assert got["resource_panel"] == (x0 + dx, y0, x1 + dx, y1)  # kanan: ikut tepi kanan
    x0, y0, x1, y1 = ref["next_button"]
    assert got["next_button"] == (x0 + dx, y0, x1 + dx, y1)
    x0, y0, x1, y1 = ref["timer"]
    assert got["timer"] == (round(x0 + dx / 2), y0, round(x1 + dx / 2), y1)  # tengah layar
    assert got["army_bar"] == (0, ref["army_bar"][1], w, 1080)  # selebar layar


def test_mask_scaled_on_smaller_screen():
    got = rects_of((1600, 720))  # skala 2/3, rasio sama
    s = 720 / 1080
    for name, (x0, y0, x1, y1), _ in config.HUD_MASK_REF:
        gx0, gy0, gx1, gy1 = got[name]
        assert abs(gx0 - x0 * s) <= 1 and abs(gy0 - y0 * s) <= 1, name
        assert abs(gx1 - x1 * s) <= 1 and abs(gy1 - y1 * s) <= 1, name


def test_mask_corner_values_are_known_anchors():
    for _, _, anchor in config.HUD_MASK_REF:
        assert isinstance(anchor, Corner) or anchor in ("TOP_CENTER", "BOTTOM_FULL")


# ---------- Titik di mask digeser sepanjang garis sisi ----------

# (sisi, titik spawn berjejer di garis sisi slope 0.75, rect HUD yang ditabrak)
_CASES = [
    (Side.TOP_LEFT, [(580, 390), (700, 300), (820, 210), (940, 120), (1060, 30)], {"timer"}),
    (Side.TOP_RIGHT, [(1640, 45), (1760, 135), (1880, 225), (2000, 315), (2120, 405)], {"resource_panel"}),
    (Side.BOTTOM_RIGHT, [(1520, 1020), (1640, 930), (1760, 840), (1880, 750), (2000, 660)], {"army_bar"}),
    (Side.BOTTOM_RIGHT, [(1760, 930), (1880, 840), (2000, 750), (2120, 660), (2240, 570)],
     {"army_bar", "next_button"}),
    (Side.BOTTOM_LEFT, [(280, 510), (400, 600), (520, 690), (640, 780), (760, 870)], {"end_battle_boost"}),
    (Side.BOTTOM_LEFT, [(520, 690), (640, 780), (760, 870), (880, 960), (1000, 1050)],
     {"end_battle_boost", "army_bar"}),
]


@pytest.mark.parametrize("side,pts,hits", _CASES)
def test_masked_points_shifted_along_same_side(side, pts, hits):
    b = line_base(side, pts)
    army = sample_army()
    rects = hud_rects(b.screen_size)
    assert {hud_hit(p, rects) for p in pts} - {None} >= hits  # kasus memang menabrak HUD
    acts = parse_plan(plan_json([{"t_ms": 0, "type": "deploy", "unit": "valkyrie", "side": side.value,
                                  "count": 10}]), b, army, b.spawn_points).actions
    out = [a.pos for a in acts if a.type == "deploy"]
    assert len(out) == 5
    zone = SafeZone(b, army)
    for p in out:
        assert hud_hit(p, rects) is None, p
        assert zone.valid(p), p
        assert on_line(p, pts[0], pts[-1]), (p, pts)
    # tetap berjejer: urut sepanjang garis, tidak menumpuk
    assert out == sorted(out)
    gaps = [math.dist(a, c) for a, c in zip(out, out[1:])]
    assert min(gaps) >= config.HUD_MIN_GAP_REF - 1.5, gaps
    # titik yang tidak di mask tidak berubah
    for p in pts:
        if hud_hit(p, rects) is None:
            assert p in out


def test_real_evidence_point_under_timer_moves_down_the_tl_edge():
    """Bukti HP asli: titik sebar (1060, 30) jatuh di teks timer atas."""
    b = line_base(Side.TOP_LEFT, [(700, 300), (1060, 30)])
    zone = SafeZone(b, sample_army())
    assert hud_hit((1060, 30), zone.rects) == "timer"
    (q,) = zone.safe_group([(1060, 30)], Side.TOP_LEFT)
    # digeser turun sepanjang tepi TL sampai tepat di bawah timer
    assert hud_hit(q, zone.rects) is None and q[1] > 120 and q[0] < 1060 and on_line(q, (700, 300), (1060, 30))


def test_hero_single_point_in_mask_shifted(caplog):
    b = line_base(Side.TOP_LEFT, [(1060, 30)])
    acts = parse_plan(plan_json([{"t_ms": 0, "type": "deploy", "unit": "barbarian_king", "side": "TL"}]),
                      b, sample_army(), b.spawn_points).actions
    (hero,) = [a for a in acts if a.type == "deploy"]
    assert hud_hit(hero.pos, hud_rects(b.screen_size)) is None
    assert hero.note == "barbarian_king sisi TL"


def test_line_without_valid_point_uses_nearest_valid(monkeypatch, caplog):
    # mask menutup semua kecuali pita kecil kanan-tengah: garis TL tidak punya titik valid
    monkeypatch.setattr(config, "HUD_MASK_REF", (
        ("a", (0, 0, 2400, 540), Corner.TOP_LEFT),
        ("b", (0, 560, 2400, 1080), Corner.BOTTOM_LEFT),
        ("c", (0, 540, 2000, 560), Corner.TOP_LEFT),
    ))
    b = line_base(Side.TOP_LEFT, [(500, 300), (620, 210)])
    zone = SafeZone(b, sample_army())
    with caplog.at_level(logging.WARNING, logger="strategy.hud"):
        out = zone.safe_group([(500, 300)], Side.TOP_LEFT, "valkyrie")
    assert zone.valid(out[0]) and out[0][0] > 2000 and 540 < out[0][1] < 560
    assert any("tidak punya titik valid" in r.message for r in caplog.records)


def test_spell_in_mask_moves_to_nearest_outside():
    b = sample_base(hidden_bottom=False)
    zone = SafeZone(b, sample_army())
    for p in [(1200, 40), (2100, 100), (2100, 780), (300, 800), (1200, 1000), (100, 100)]:
        q = zone.safe_point(p)
        assert hud_hit(q, zone.rects) is None and zone.valid(q), (p, q)
    q = zone.safe_point((1200, 40))
    assert q[1] > 120 and abs(q[0] - 1200) <= 5  # tepat di bawah timer
    assert zone.safe_point((1200, 540)) == (1200, 540)  # di luar mask: tidak berubah


def test_llm_spell_target_under_hud_shifted():
    b = sample_base(hidden_bottom=False)
    th = Detection("TownHall", BBox(1170, 10, 60, 60), 0.9)  # TH (palsu) di bawah timer
    b = dataclasses.replace(b, town_hall=th, defenses=[])
    acts = parse_plan(plan_json([
        {"t_ms": 0, "type": "deploy", "unit": "valkyrie", "side": "TL", "count": 6},
        {"t_ms": 2000, "type": "spell", "unit": "lightning", "target": "TH", "count": 2},
    ]), b, sample_army(), b.spawn_points).actions
    (sp,) = [a for a in acts if a.type == "spell"]
    assert hud_hit(sp.pos, hud_rects(b.screen_size)) is None
    assert sp.note == "lightning ke TH"


# ---------- Note deterministik ----------

_NOTE_RE = re.compile(r"^(\w+ sisi (TL|TR|BL|BR)( \d+/\d+)?|\w+ ke \S+|hero ability|tunggu)$")


def test_notes_deterministic_llm_and_rules():
    b, army = sample_base(), sample_army()
    text = plan_json([
        {"t_ms": 0, "type": "deploy", "unit": "valkyrie", "side": "TL", "count": 9, "note": "abaikan aku"},
        {"t_ms": 500, "type": "deploy", "unit": "barbarian_king", "side": "TL"},
        {"t_ms": 900, "type": "wait"},
        {"t_ms": 2000, "type": "spell", "unit": "rage", "target": "PATH1"},
        {"t_ms": 5000, "type": "hero_ability", "unit": "barbarian_king", "note": "x"},
    ])
    acts = parse_plan(text, b, army, usable_spawn_points(b, army)).actions
    notes = [a.note for a in acts if a.type != "end"]
    assert all(_NOTE_RE.match(n) for n in notes), notes
    valk = [a.note for a in acts if a.unit == "valkyrie"]
    assert valk[-1] == "valkyrie sisi TL 9/9" and valk[0].startswith("valkyrie sisi TL ")
    assert "barbarian_king sisi TL" in notes and "hero ability" in notes and "tunggu" in notes
    assert "rage ke PATH1" in notes and "abaikan aku" not in notes
    # sama persis kalau diulang (deterministik)
    assert [a.note for a in parse_plan(text, b, army, usable_spawn_points(b, army)).actions] == \
        [a.note for a in acts]

    plan = rule_based_plan(b, army)
    notes = [a.note for a in plan.actions if a.type != "end"]
    assert notes and all(_NOTE_RE.match(n) for n in notes), notes


def test_prompt_does_not_ask_for_note():
    b, army = sample_base(), sample_army()
    sys_msg = build_messages(b, army, usable_spawn_points(b, army))[0]["content"]
    assert '"note"' not in sys_msg and "Tanpa note" in sys_msg


# ---------- Lightning ke Air Defense ----------

def _ad(x, y):
    return Detection("AirDefense", BBox(x - 35, y - 35, 70, 70), 0.9)


def _lightning_army(n):
    return [dataclasses.replace(s, count=n) if s.name == "lightning" else s for s in sample_army()]


def _with_lightning(b, army, target="TH", count=None):
    n = next(s.count for s in army if s.name == "lightning")
    return parse_plan(plan_json([
        {"t_ms": 0, "type": "deploy", "unit": "valkyrie", "side": "TL", "count": 10},
        {"t_ms": 2500, "type": "spell", "unit": "lightning", "target": target, "count": count or n},
    ]), b, army, usable_spawn_points(b, army)).actions


def test_lightning_overridden_to_nearest_ad_then_next():
    b = sample_base()
    near, far = _ad(900, 330), _ad(1500, 700)  # TL deploy -> AD kiri-atas paling dekat
    wt = Detection("WizardTower", BBox(1270, 570, 60, 60), 0.8)
    b = dataclasses.replace(b, defenses=[wt, far, near])
    army = _lightning_army(5)
    acts = _with_lightning(b, army, target="TH")
    zaps = [a for a in acts if a.unit == "lightning"]
    assert [(a.pos, a.count) for a in zaps] == [(near.bbox.center, config.LIGHTNING_PER_AD),
                                                 (far.bbox.center, 5 - config.LIGHTNING_PER_AD)]
    assert all(a.note == "lightning ke AD" for a in zaps)
    assert zaps[0].t_ms == 2500 and zaps[1].t_ms > zaps[0].t_ms


def test_lightning_extra_zaps_stack_on_first_ad():
    b = dataclasses.replace(sample_base(), defenses=[_ad(900, 330)])
    acts = _with_lightning(b, _lightning_army(5))
    zaps = [a for a in acts if a.unit == "lightning"]
    assert [(a.pos, a.count) for a in zaps] == [((900, 330), 5)]


def test_no_ad_keeps_llm_target():
    b = sample_base()
    b = dataclasses.replace(b, defenses=[d for d in b.defenses if d.label != "AirDefense"])
    acts = _with_lightning(b, sample_army(), target="TH")
    (zap,) = [a for a in acts if a.unit == "lightning"]
    assert zap.pos == b.town_hall.bbox.center and zap.note == "lightning ke TH"


def test_rule_based_lightning_to_ad_and_without_ad():
    b = sample_base()
    plan = rule_based_plan(b, sample_army())
    (zap,) = [a for a in plan.actions if a.unit == "lightning"]
    assert zap.pos == b.defenses[0].bbox.center and zap.note == "lightning ke AD"

    no_ad = dataclasses.replace(b, defenses=[d for d in b.defenses if d.label != "AirDefense"])
    plan = rule_based_plan(no_ad, sample_army())
    (zap,) = [a for a in plan.actions if a.unit == "lightning"]
    assert zap.pos == no_ad.defenses[0].bbox.center and zap.note == "lightning ke WT"


def test_prompt_offers_ad_target():
    b, army = sample_base(), sample_army()
    sys_msg = build_messages(b, army, usable_spawn_points(b, army))[0]["content"]
    assert "lightning ke AD (D0)" in sys_msg
    no_ad = dataclasses.replace(b, defenses=b.defenses[1:])
    sys_msg = build_messages(no_ad, army, usable_spawn_points(no_ad, army))[0]["content"]
    assert "ke AD" not in sys_msg


# ---------- Vision asli pada fixture ----------

# spawn point vision di fixture ini menabrak timer (001, 007, 021) dan panel loot (033)
_FIXTURES = ["base_001.png", "base_007.png", "base_021.png", "base_033.png", "base_045.png"]


@pytest.fixture(scope="module")
def real_bases():
    cv2 = pytest.importorskip("cv2")
    from pathlib import Path

    from vision import Vision

    root = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "bases"
    v = Vision()
    out = []
    for name in _FIXTURES:
        img = cv2.imread(str(root / name))
        assert img is not None, name
        out.append((name, v.analyze_base(img), v.detect_army(img)))
    return out


def _fake_llm_text(b, army, spawns):
    """LLM palsu: deploy semua troop/hero ke tiap sisi bergantian + spell ke semua target."""
    sides = sorted({sp.side for sp in spawns}, key=lambda s: s.value)
    acts, t = [], 0
    ready = [s for s in army if s.ready and s.count > 0]
    for i, s in enumerate(x for x in ready if x.kind != "spell"):
        acts.append({"t_ms": t, "type": "deploy", "unit": s.name, "side": sides[i % len(sides)].value,
                     "count": s.count})
        t += 1000
    targets = (["TH"] if b.town_hall else []) + [f"D{i}" for i in range(len(b.defenses))] + ["PATH1", "CORE"]
    for i, s in enumerate(x for x in ready if x.kind == "spell"):
        tgt = targets[i % len(targets)]
        if tgt == "PATH1" and s.name not in config.PATH_TARGET_SPELLS:
            tgt = "CORE"
        acts.append({"t_ms": t, "type": "spell", "unit": s.name, "target": tgt, "count": s.count})
    return plan_json(acts)


def test_real_fixtures_no_plan_point_in_mask(real_bases):
    checked = 0
    for name, b, army in real_bases:
        rects = hud_rects(b.screen_size)
        spawns = usable_spawn_points(b, army)
        plans = [rule_based_plan(b, army)]
        text = _fake_llm_text(b, army, spawns)
        strat = LLMStrategy(llm=lambda m, t, _x=text: _x)
        plans.append(strat.plan_attack(b, army))
        assert strat.last_fallback_reason is None, (name, strat.last_fallback_reason)
        # tiap sisi juga diuji: troop utama disebar di sisi itu
        troop = next(s for s in army if s.ready and s.kind == "troop")
        for side in {sp.side for sp in spawns}:
            raw = [{"t_ms": 0, "type": "deploy", "unit": troop.name, "side": side.value, "count": troop.count}]
            plans.append(dataclasses.replace(plans[0], actions=parse_plan(plan_json(raw), b, army, spawns).actions))
        for plan in plans:
            pts = [a.pos for a in plan.actions if a.pos is not None]
            assert pts, name
            for a in plan.actions:
                if a.pos is not None:
                    assert hud_hit(a.pos, rects) is None, (name, a)
                    assert a.note, (name, a)
            checked += len(pts)
    assert checked > 50
