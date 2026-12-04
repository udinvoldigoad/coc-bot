"""Test deploy tersebar + output LLM ringkas (tanpa API asli)."""

from __future__ import annotations

import dataclasses
import json

import pytest

from core.contracts import BattlePlan, Detection, BBox, Side, SpawnPoint
from core.fakes import sample_army, sample_base
from strategy import LLMStrategy, config, rule_based_plan
from strategy.geometry import deploy_box, edge_slope, side_spawns_sorted, split_count, spread_window
from strategy.parse import PlanError, parse_plan
from strategy.prompt import build_messages

# Sisi BL: 7 titik sepanjang tepi kiri-bawah, id sengaja diacak (urutan != urutan sisi).
_BL = [(400, 600), (500, 667), (600, 733), (700, 800), (800, 867), (900, 933), (1000, 1000)]
_BL_IDS = [6, 2, 4, 0, 5, 1, 3]


@pytest.fixture(autouse=True)
def no_hud_mask(request, monkeypatch):
    """Koordinat sintetis di file ini sengaja tidak memperhitungkan HUD; mask diuji di
    test_hud.py. Test fixture asli (test_real_*) tetap memakai mask."""
    if not request.node.name.startswith("test_real"):
        monkeypatch.setattr(config, "HUD_MASK_REF", ())


@pytest.fixture(autouse=True)
def hermetic_env(monkeypatch):
    monkeypatch.setattr(config, "ENV_FILES", ())
    for k in (config.ENV_BASE_URL, config.ENV_API_KEY, config.ENV_MODEL, config.ENV_TIMEOUT,
              config.ENV_REASONING_EFFORT):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def army():
    return sample_army()


@pytest.fixture
def base():
    """7 spawn BL, 2 spawn TR, 1 spawn TL, 0 spawn BR; bawah tidak tertutup."""
    spawns = [SpawnPoint(sid, pos, Side.BOTTOM_LEFT) for sid, pos in zip(_BL_IDS, _BL)]
    spawns += [SpawnPoint(7, (1550, 200), Side.TOP_RIGHT), SpawnPoint(8, (1700, 300), Side.TOP_RIGHT),
               SpawnPoint(9, (850, 200), Side.TOP_LEFT)]
    return dataclasses.replace(sample_base(), spawn_points=spawns, hidden_bottom=False)


def plan_json(actions, reasoning="tes"):
    return json.dumps({"reasoning": reasoning, "actions": actions})


def parse(actions, base, army):
    return parse_plan(plan_json(actions), base, army, base.spawn_points).actions


def deploys_of(actions, unit):
    return [a for a in actions if a.type == "deploy" and a.unit == unit]


def bl_index(pos):
    return _BL.index(pos)


def assert_adjacent_on_bl(acts):
    idx = [bl_index(a.pos) for a in acts]
    assert idx == list(range(idx[0], idx[0] + len(idx))), idx


# ---------- helper geometri ----------

def test_split_count_never_zero():
    assert split_count(12, 5) == [3, 3, 2, 2, 2]
    assert split_count(2, 5) == [1, 1]
    assert split_count(1, 3) == [1]


def test_side_sorted_along_edge(base):
    assert [sp.pos for sp in side_spawns_sorted(base.spawn_points, Side.BOTTOM_LEFT)] == _BL


def test_window_clamped_at_edge(base):
    ordered = side_spawns_sorted(base.spawn_points, Side.BOTTOM_LEFT)
    assert spread_window(ordered, 20, anchor=ordered[0]) == ordered[:5]
    assert spread_window(ordered, 20, anchor=ordered[-1]) == ordered[-5:]
    assert spread_window(ordered, 20) == ordered[1:6]  # tengah sisi


# ---------- format baru: side ----------

def test_side_deploy_spreads_3_to_5_adjacent_points(base, army):
    acts = parse([{"t_ms": 1000, "type": "deploy", "unit": "valkyrie", "side": "BL", "count": 12}], base, army)
    vals = deploys_of(acts, "valkyrie")
    assert 3 <= len(vals) <= 5 and len(vals) == config.SPREAD_MAX_POINTS
    assert_adjacent_on_bl(vals)
    assert sum(a.count for a in vals) == 12 and all(a.count >= 1 for a in vals)
    assert [a.t_ms for a in vals] == [1000 + j * config.SPREAD_STEP_MS for j in range(len(vals))]
    BattlePlan(acts)


@pytest.mark.parametrize("side", ["BL", "BOTTOM_LEFT", "bottom-left"])
def test_side_names_accepted(side, base, army):
    acts = parse([{"t_ms": 0, "type": "deploy", "unit": "wizard", "side": side, "count": 8}], base, army)
    assert all(bl_index(a.pos) >= 0 for a in deploys_of(acts, "wizard"))


def test_small_count_no_zero_points(base, army):
    acts = parse([{"t_ms": 0, "type": "deploy", "unit": "wizard", "side": "BL", "count": 2}], base, army)
    w = deploys_of(acts, "wizard")
    assert [a.count for a in w] == [1, 1]
    assert_adjacent_on_bl(w)


def assert_line(acts, base, army, side, total):
    """3-5 titik, total count benar, dalam layar di atas bar army, urut x, sepanjang tepi sisi."""
    assert 3 <= len(acts) <= config.SPREAD_MAX_POINTS
    assert sum(a.count for a in acts) == total and all(a.count >= 1 for a in acts)
    x0, y0, x1, y1 = deploy_box(base, army)
    w, h = base.screen_size
    assert all(0 <= a.pos[0] < w and 0 <= a.pos[1] < h for a in acts)
    assert all(x0 - 1 <= a.pos[0] <= x1 + 1 and y0 - 1 <= a.pos[1] <= y1 + 1 for a in acts)
    xs = [a.pos[0] for a in acts]
    assert xs == sorted(xs) and len(set(a.pos for a in acts)) == len(acts)
    ys = [a.pos[1] for a in acts]
    sign = -1 if side in (Side.TOP_LEFT, Side.BOTTOM_RIGHT) else 1
    assert all(sign * (b - a) >= 0 for a, b in zip(ys, ys[1:])), ys  # arah tepi sisi
    assert [a.t_ms for a in acts] == sorted(a.t_ms for a in acts)


def test_side_with_two_spawns_interpolates(army):
    b = dataclasses.replace(sample_base(), spawn_points=[
        SpawnPoint(0, (1450, 150), Side.TOP_RIGHT), SpawnPoint(1, (1850, 450), Side.TOP_RIGHT)])
    acts = parse([{"t_ms": 0, "type": "deploy", "unit": "valkyrie", "side": "TR", "count": 12}], b, army)
    v = deploys_of(acts, "valkyrie")
    assert_line(v, b, army, Side.TOP_RIGHT, 12)
    assert len(v) == 5
    assert v[0].pos == (1450, 150) and v[-1].pos == (1850, 450)  # ujung = spawn asli
    assert [a.pos for a in v][2] == (1650, 300)  # midpoint
    for a in v:  # semua di segmen antar spawn
        assert abs((a.pos[1] - 150) - (a.pos[0] - 1450) * 0.75) <= 2


def test_two_close_spawns_line_extended(base, army):
    # TR: (1550,200)-(1700,300) terlalu pendek untuk 5 titik -> diperpanjang searah segmen
    v = deploys_of(parse([{"t_ms": 0, "type": "deploy", "unit": "valkyrie", "side": "TR", "count": 12}],
                         base, army), "valkyrie")
    assert_line(v, base, army, Side.TOP_RIGHT, 12)
    for a in v:
        assert abs((a.pos[1] - 200) - (a.pos[0] - 1550) * 100 / 150) <= 2


def test_side_with_one_spawn_offsets_along_edge(base, army):
    acts = parse([{"t_ms": 0, "type": "deploy", "unit": "wizard", "side": "TL", "count": 8}], base, army)
    w = deploys_of(acts, "wizard")
    assert_line(w, base, army, Side.TOP_LEFT, 8)
    assert (850, 200) in [a.pos for a in w]  # garis lewat spawn asli


@pytest.mark.parametrize("count, n", [(3, 3), (4, 4), (5, 5), (9, 5)])
def test_point_count_is_min_max_and_count(count, n, base, army):
    acts = parse([{"t_ms": 0, "type": "deploy", "unit": "valkyrie", "side": "TL", "count": count}], base, army)
    assert len(deploys_of(acts, "valkyrie")) == n


def test_one_spawn_near_screen_edge_clamped(army):
    b = dataclasses.replace(sample_base(), hidden_bottom=True,
                            spawn_points=[SpawnPoint(0, (40, 860), Side.BOTTOM_LEFT)])
    acts = parse([{"t_ms": 0, "type": "deploy", "unit": "valkyrie", "spawn_id": 0, "count": 12}], b, army)
    assert_line(deploys_of(acts, "valkyrie"), b, army, Side.BOTTOM_LEFT, 12)


def test_slope_from_other_sides(base):
    # TR (2 spawn) slope 100/150 -> TL pakai -0.667, bukan konstanta
    assert edge_slope(Side.TOP_LEFT, base.spawn_points) == pytest.approx(-100 / 150)
    assert edge_slope(Side.TOP_LEFT, []) == -config.SPREAD_EDGE_SLOPE


def test_hero_siege_cc_single_point(base, army):
    acts = parse([
        {"t_ms": 0, "type": "deploy", "unit": "valkyrie", "side": "BL", "count": 12},
        {"t_ms": 500, "type": "deploy", "unit": "wall_wrecker", "side": "BL"},
        {"t_ms": 600, "type": "deploy", "unit": "clan_castle", "side": "BL"},
        {"t_ms": 2000, "type": "deploy", "unit": "barbarian_king", "spawn_id": 6},
        {"t_ms": 3000, "type": "hero_ability", "unit": "barbarian_king"},
    ], base, army)
    for unit in ("wall_wrecker", "clan_castle"):
        (d,) = deploys_of(acts, unit)
        assert d.pos == _BL[len(_BL) // 2]
    (k,) = deploys_of(acts, "barbarian_king")
    assert k.pos == _BL[0]  # spawn_id 6 = titik pertama sisi


def test_spawn_ids_explicit(base, army):
    acts = parse([{"t_ms": 0, "type": "deploy", "unit": "valkyrie", "spawn_ids": [0, 5, 1], "count": 7}], base, army)
    v = deploys_of(acts, "valkyrie")
    assert_line(v, base, army, Side.BOTTOM_LEFT, 7)
    assert len(v) == 5


def test_spawn_ids_enough_points_used_exactly(base, army):
    acts = parse([{"t_ms": 0, "type": "deploy", "unit": "wizard", "spawn_ids": [0, 5, 1], "count": 3}], base, army)
    assert [(a.pos, a.count) for a in deploys_of(acts, "wizard")] == [(_BL[3], 1), (_BL[4], 1), (_BL[5], 1)]


@pytest.mark.parametrize("action, msg", [
    ({"side": "XX"}, "tidak dikenal"),
    ({"side": "BR"}, "tidak punya spawn point"),
    ({"spawn_ids": []}, "spawn_ids wajib"),
    ({"spawn_ids": [0, 99]}, "spawn_id 99 tidak ada"),
])
def test_bad_side_rejected(action, msg, base, army):
    raw = {"t_ms": 0, "type": "deploy", "unit": "wizard", "count": 2, **action}
    with pytest.raises(PlanError) as ei:
        parse([raw], base, army)
    assert any(msg in e for e in ei.value.errors), ei.value.errors


# ---------- format lama: spawn_id tunggal ----------

def test_old_spawn_id_spreads_around_anchor(base, army):
    acts = parse([{"t_ms": 0, "type": "deploy", "unit": "valkyrie", "spawn_id": 3, "count": 12}], base, army)
    v = deploys_of(acts, "valkyrie")
    assert len(v) == 5 and _BL[-1] in [a.pos for a in v]  # spawn 3 = ujung sisi, jendela di-clamp
    assert_adjacent_on_bl(v)
    assert sum(a.count for a in v) == 12


def test_old_spawn_id_count_one_stays_on_spawn(base, army):
    acts = parse([{"t_ms": 0, "type": "deploy", "unit": "wizard", "spawn_id": 4, "count": 1}], base, army)
    assert [a.pos for a in deploys_of(acts, "wizard")] == [_BL[2]]


# ---------- batas output ----------

def test_actions_capped_at_max_before_expansion(base, army):
    raw = [{"t_ms": 0, "type": "deploy", "unit": "valkyrie", "side": "BL", "count": 12},
           {"t_ms": 10, "type": "end"}]
    raw += [{"t_ms": 100 * i, "type": "wait"} for i in range(1, config.LLM_MAX_ACTIONS + 3)]
    acts = parse(raw, base, army)
    assert len(deploys_of(acts, "valkyrie")) == 5  # ekspansi tidak dihitung ke batas
    assert len([a for a in acts if a.type == "wait"]) == config.LLM_MAX_ACTIONS - 1
    assert acts[-1].type == "end" and [a.type for a in acts].count("end") == 1


def test_note_deterministic_llm_note_ignored(base, army):
    acts = parse([{"t_ms": 0, "type": "deploy", "unit": "wizard", "side": "BL", "count": 3,
                   "note": "a b c d e f g"}], base, army)
    assert [a.note for a in deploys_of(acts, "wizard")] == [f"wizard sisi BL {i}/3" for i in (1, 2, 3)]


def test_llm_strategy_end_to_end_side_format(base, army):
    text = plan_json([
        {"t_ms": 0, "type": "deploy", "unit": "valkyrie", "side": "BL", "count": 12},
        {"t_ms": 0, "type": "deploy", "unit": "wizard", "side": "BL", "count": 8},
        {"t_ms": 2000, "type": "deploy", "unit": "barbarian_king", "side": "BL"},
        {"t_ms": 3000, "type": "spell", "unit": "rage", "target": "PATH1"},
    ])
    strat = LLMStrategy(llm=lambda m, t: text)
    plan = strat.plan_attack(base, army)
    assert strat.last_fallback_reason is None
    assert len(deploys_of(plan.actions, "valkyrie")) == 5
    assert len(deploys_of(plan.actions, "wizard")) == 5
    assert len(deploys_of(plan.actions, "barbarian_king")) == 1


# ---------- rule-based ----------

def test_rule_based_also_spreads(base, army):
    plan = rule_based_plan(base, army)
    for unit, total in (("valkyrie", 12), ("wizard", 8)):
        d = deploys_of(plan.actions, unit)
        assert 3 <= len(d) <= 5
        assert_adjacent_on_bl(d)
        assert sum(a.count for a in d) == total
    for unit in ("wall_wrecker", "clan_castle", "barbarian_king"):
        assert len(deploys_of(plan.actions, unit)) == 1


def test_rule_based_few_spawns_side(army):
    b = dataclasses.replace(sample_base(), hidden_bottom=False)  # BL: 2 spawn
    plan = rule_based_plan(b, army)
    for unit, total in (("valkyrie", 12), ("wizard", 8)):
        assert_line(deploys_of(plan.actions, unit), b, army, Side.BOTTOM_LEFT, total)
    assert len(deploys_of(plan.actions, "barbarian_king")) == 1


# ---------- ukuran prompt ----------

def _big_base():
    """Base besar: 40 spawn (10 per sisi) + 20 defense."""
    b = sample_base()
    spawns = [SpawnPoint(i, (100 + i * 50, 100 + (i % 10) * 60), list(Side)[i // 10]) for i in range(40)]
    defs = [Detection("Cannon", BBox(500 + i * 40, 300 + i * 10, 40, 40), 0.9) for i in range(20)]
    return dataclasses.replace(b, spawn_points=spawns, defenses=defs, hidden_bottom=False)


def test_prompt_size_bounded(army):
    msgs = build_messages(sample_base(), army, sample_base().spawn_points)
    assert len(msgs[0]["content"]) < 1000
    user = msgs[1]["content"]
    assert len(user) < 450
    big = _big_base()
    payload = json.loads(build_messages(big, army, big.spawn_points)[1]["content"])
    assert len(payload["spawns"]) == 4  # 1 per sisi, tidak membengkak dengan jumlah spawn
    assert len(json.dumps(payload, separators=(",", ":"))) < 1300


# ---------- Vision asli pada fixture ----------

_FIXTURES = ["base_001.png", "base_003.png", "base_008.png"]  # sisi dengan 1-2 spawn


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


def test_real_fixture_troops_spread_to_3_points(real_bases):
    from strategy.geometry import usable_spawn_points

    checked = 0
    for name, b, a in real_bases:
        spawns = usable_spawn_points(b, a)
        troops = [s for s in a if s.ready and s.kind == "troop" and s.count >= 3]
        assert troops, name
        unit = troops[0]
        for side in {sp.side for sp in spawns}:
            raw = [{"t_ms": 0, "type": "deploy", "unit": unit.name, "side": side.value, "count": unit.count}]
            acts = parse_plan(plan_json(raw), b, a, spawns).actions
            assert_line(deploys_of(acts, unit.name), b, a, side, unit.count)
            checked += 1
        plan = rule_based_plan(b, a)
        for s in troops:
            assert len(deploys_of(plan.actions, s.name)) >= config.SPREAD_MIN_POINTS, (name, s.name)
    assert checked >= 6
