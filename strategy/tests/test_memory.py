"""T51: playbook pro + memori taktik episodik + wiring ke LLMStrategy."""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path

import pytest

from core.contracts import Action, ArmySlot, BaseAnalysis, BattlePlan, BBox, Detection
from core.fakes import sample_army, sample_base
from strategy import LLMStrategy, config
from strategy.memory import (
    AVOID_SCORE,
    STAGE2_FLOOR,
    WIN_SCORE,
    BattleEpisode,
    StrategyMemory,
    base_summary,
    make_lesson,
    plan_summary,
    safe_recall,
    score_episode,
)
from strategy.playbook import select_pro_playbook
from strategy.prompt import MEMORY_HEADER, build_messages
from strategy.tests.test_strategy import GOOD, MockLLM


@pytest.fixture(autouse=True)
def hermetic(monkeypatch):
    monkeypatch.setattr(config, "HUD_MASK_REF", ())
    monkeypatch.setattr(config, "ENV_FILES", ())
    for k in (config.ENV_BASE_URL, config.ENV_API_KEY, config.ENV_MODEL, config.ENV_TIMEOUT,
              config.ENV_REASONING_EFFORT):
        monkeypatch.delenv(k, raising=False)


def slot(name, kind="troop", count=1, ready=True):
    return ArmySlot(name, kind, count, (100, 1000), ready)


def det(label, x, y):
    return Detection(label, BBox(x, y, 40, 40), 0.9)


AIR_ARMY = [slot("dragon", count=10), slot("balloon", count=6), slot("lightning", "spell", 4),
            slot("rage", "spell", 2), slot("archer_queen", "hero")]
GROUND_ARMY = [slot("yeti", count=6), slot("wall_breaker", count=4), slot("healer", count=4),
               slot("bowler", count=6), slot("heal", "spell", 2), slot("poison", "spell", 1),
               slot("archer_queen", "hero"), slot("grand_warden", "hero")]
HYBRID_ARMY = [slot("giant", count=4), slot("hog_rider", count=10), slot("miner", count=8),
               slot("dragon", count=2), slot("freeze", "spell", 2), slot("barbarian_king", "hero")]
BB_ARMY = [slot("boxer_giant"), slot("baby_dragon", count=4), slot("sneaky_archer", count=4),
           slot("cannon_cart"), slot("battle_machine", "hero")]


def bb_base():
    b = sample_base()
    return dataclasses.replace(
        b, town_hall=det("BuilderHall", 1180, 520),
        defenses=[det("Crusher", 800, 750), det("AirBombs", 1600, 300), det("Firecrackers", 900, 300)])


# ---------- playbook ----------

def test_playbook_home_air():
    txt = select_pro_playbook("home", sample_base(), AIR_ARMY)
    assert len(txt) <= 320
    assert "AIR:" in txt and "lightning" in txt and "dragon" in txt
    assert "Rage" in txt
    assert "yeti" not in txt and "Heal" not in txt and "Baby Dragon" not in txt


def test_playbook_home_ground():
    txt = select_pro_playbook("home", sample_base(), GROUND_ARMY)
    assert len(txt) <= 320
    assert "GROUND" in txt and "yeti" in txt and "WB" in txt and "healer" in txt
    assert "AIR:" not in txt and "Rage" not in txt


def test_playbook_home_hybrid():
    txt = select_pro_playbook("home", sample_base(), HYBRID_ARMY)
    assert len(txt) <= 320
    assert "AIR:" in txt and "GROUND" in txt and "giant" in txt


def test_playbook_ignores_not_ready_units():
    army = [slot("dragon", count=5, ready=False), slot("yeti", count=3)]
    txt = select_pro_playbook("home", sample_base(), army)
    assert "dragon" not in txt and "yeti" in txt


def test_playbook_builder_stage1():
    txt = select_pro_playbook("builder", bb_base(), BB_ARMY, stage=1)
    assert len(txt) <= 320
    assert "Crusher" in txt and "funnel" in txt
    assert "Baby Dragon" in txt and "AirBombs" in txt
    assert "Sneaky Archer" in txt
    assert "STAGE2" not in txt


def test_playbook_builder_stage2():
    txt = select_pro_playbook("builder", bb_base(), BB_ARMY, stage=2)
    assert len(txt) <= 320
    assert txt.startswith("STAGE2") and "O.T.T.O" in txt


@pytest.mark.parametrize("max_chars", [0, 10, 60, 150])
def test_playbook_respects_small_cap(max_chars):
    for mode, army in (("home", GROUND_ARMY), ("builder", BB_ARMY)):
        assert len(select_pro_playbook(mode, bb_base(), army, max_chars=max_chars)) <= max_chars


def test_playbook_empty_base_and_army():
    b = dataclasses.replace(sample_base(), town_hall=None, defenses=[], core_center=None)
    assert len(select_pro_playbook("home", b, [])) <= 320
    assert len(select_pro_playbook("builder", b, [], stage=2)) <= 320


# ---------- ringkasan ----------

def _plan(*actions):
    return BattlePlan(list(actions) + [Action(t_ms=actions[-1].t_ms if actions else 0, type="end")])


def test_summaries_two_side():
    b = sample_base()
    plan = _plan(Action(0, "deploy", "valkyrie", (700, 300), 6), Action(0, "deploy", "valkyrie", (1550, 200), 6),
                 Action(3000, "spell", "rage", (1200, 540)), Action(6000, "hero_ability", "barbarian_king"))
    sides, style, abil, spells = plan_summary(b, plan)
    assert sides == ["TL", "TR"] and style == "two_side_funnel"
    assert abil == ["barbarian_king"] and spells == ["rage"]


def test_summaries_staggered_wide_single():
    b = sample_base()
    stag = _plan(Action(0, "deploy", "sneaky_archer", (700, 300)), Action(1500, "deploy", "sneaky_archer", (700, 300)))
    assert plan_summary(b, stag)[1] == "staggered"
    wide = _plan(Action(0, "deploy", "baby_dragon", (650, 350)), Action(0, "deploy", "baby_dragon", (760, 260)),
                 Action(0, "deploy", "baby_dragon", (870, 190)))
    assert plan_summary(b, wide)[1] == "wide_spread"
    single = _plan(Action(0, "deploy", "giant", (700, 300), 5))
    assert plan_summary(b, single) == (["TL"], "single_point", [], [])
    assert plan_summary(b, None)[1] == "single_point"


def test_summaries_without_spawns_uses_core_quadrant():
    b = dataclasses.replace(sample_base(), spawn_points=[])
    plan = _plan(Action(0, "deploy", "giant", (2000, 900)))
    assert plan_summary(b, plan)[0] == ["BR"]


def test_base_summary_handles_missing():
    assert base_summary("home", sample_base()) == "th=TownHall,ad=1,def=2,core=center"
    empty = dataclasses.replace(sample_base(), town_hall=None, defenses=[], core_center=None)
    assert base_summary("home", empty) == "th=none,ad=0,def=0,core=unknown"
    assert base_summary("home", None) == "unknown"
    sig = base_summary("builder", bb_base())
    assert sig.startswith("bh=BuilderHall,crusher=BL,air_bombs=TR")


# ---------- skor ----------

def test_score_home():
    assert score_episode("home", 3, 100) == 1.0
    assert score_episode("home", 1, 50) == pytest.approx(0.5 * 1 / 3 + 0.25, abs=1e-3)
    assert score_episode("home", 2, None) == pytest.approx(2 / 3, abs=1e-3)
    assert score_episode("home", None, 80) == 0.8
    assert score_episode("home", None, None) == 0.5
    assert score_episode("home", None, None, fallback=True) < 0.5


def test_score_builder():
    # persen > 100 / bintang > 3 = Stage 2 tercapai: skala 6★/200% di atas lantai 0.70.
    assert 0.90 <= score_episode("builder", None, 150) < 1.0
    assert score_episode("builder", None, 200) == 1.0
    assert score_episode("builder", 6, 200, stages_played=2) == 1.0
    assert score_episode("builder", 2, 60) == pytest.approx(0.68 * 0.6 + 0.42 * 2 / 3, abs=1e-3)
    assert score_episode("builder", 1, 30, stages_played=2) >= 0.70
    assert 0.0 <= score_episode("builder", None, None) <= 1.0


@pytest.mark.parametrize("stars,pct,lo,hi,verdict", [
    (0, 29, 0.18, 0.24, "AVOID"), (0, 34, 0.18, 0.24, "AVOID"),
    (1, 50, 0.48, 0.56, "MIXED"), (1, 60, 0.48, 0.56, "MIXED"),
    (2, 60, 0.65, 0.80, "PROVEN"), (2, 61, 0.65, 0.80, "PROVEN"), (2, 65, 0.65, 0.80, "PROVEN"),
    (3, 100, 0.85, 0.90, "PROVEN"),
])
def test_score_builder_stage1_real_scale(stars, pct, lo, hi, verdict):
    """bb_pro_live_2: 2★ 61% dulu 0.385 & 1★ 60% 0.330 (dicap AVOID) karena dibagi 150%/6★."""
    s = score_episode("builder", stars, pct, stages_played=1)
    assert lo <= s <= hi
    lesson = make_lesson("builder", s, "two_side_funnel", ["TL", "TR"], ["boxer_giant"], [], stars, pct, False)
    assert lesson.startswith(verdict)


def test_score_builder_stage2_floor_monotonic():
    prev = 0.0
    for stars, pct in ((0, 0), (1, 30), (3, 100), (4, 140), (5, 170), (6, 200)):
        s = score_episode("builder", stars, pct, stages_played=2)
        assert s >= STAGE2_FLOOR and s >= prev
        prev = s
    assert prev == 1.0
    assert score_episode("builder", 6, 200, stages_played=2) > score_episode("builder", 3, 100, stages_played=1)


def test_lesson_two_side_funnel_with_abilities_no_generic_tank_tip():
    s = score_episode("builder", 0, 34)
    lesson = make_lesson("builder", s, "two_side_funnel", ["BR", "TR"], ["baby_dragon", "boxer_giant"], [],
                         0, 34, False)
    assert lesson.startswith("AVOID") and "tank first" not in lesson
    assert "switch entry side away from key defense" in lesson


def _legacy_builder_file(path):
    """Episode builder lama (rumus persen/150 & bintang/6) seperti di debug_out/bb_pro_live_2."""
    mem = StrategyMemory(path)
    p = _plan(Action(0, "deploy", "boxer_giant", (700, 300)), Action(0, "deploy", "baby_dragon", (1550, 200)),
              Action(5000, "hero_ability", "boxer_giant"))
    for stars, pct in ((2, 61), (1, 60), (0, 34)):
        _record(mem, mode="builder", army=BB_ARMY, base=bb_base(), plan=p, stars=stars, destruction_pct=pct)
    _record(mem, plan=p, stars=3, destruction_pct=100)
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    old = {(2, 61): (0.385, "AVOID: old"), (1, 60): (0.33, "AVOID: old"), (0, 34): (0.159, "AVOID: old")}
    for e in data["episodes"]:
        if e["mode"] == "builder":
            e["score"], e["lesson"] = old[(e["stars"], e["destruction_pct"])]
    Path(path).write_text(json.dumps(data), encoding="utf-8")
    return data


def test_recalibrate_fixes_legacy_builder_episodes(tmp_path):
    path = tmp_path / "mem.json"
    legacy = _legacy_builder_file(path)
    mem = StrategyMemory(path)  # kalibrasi ulang otomatis saat load
    by = {(e.stars, e.destruction_pct): e for e in mem.episodes if e.mode == "builder"}
    assert by[(2, 61)].score >= WIN_SCORE and by[(2, 61)].lesson.startswith("PROVEN")
    assert AVOID_SCORE < by[(1, 60)].score < WIN_SCORE and by[(1, 60)].lesson.startswith("MIXED")
    assert by[(0, 34)].score <= AVOID_SCORE and "tank first" not in by[(0, 34)].lesson
    home = [e for e in mem.episodes if e.mode == "home"][0]
    assert home.score == next(e["score"] for e in legacy["episodes"] if e["mode"] == "home")
    data = json.loads(path.read_text(encoding="utf-8"))  # tersimpan, schema tetap v1
    assert data["version"] == 1 and len(data["episodes"]) == 4
    assert {e["score"] for e in data["episodes"] if e["mode"] == "builder"} == {e.score for e in by.values()}
    assert mem.recalibrate() == 0  # idempoten
    assert not list(tmp_path.glob("*.tmp"))


def test_recalibrate_counts_and_disabled(tmp_path):
    path = tmp_path / "mem.json"
    _legacy_builder_file(path)
    raw = StrategyMemory(path, enabled=False)
    assert raw.recalibrate() == 0
    mem = StrategyMemory(None)
    mem._episodes = [dataclasses.replace(e, score=0.1, lesson="AVOID: old")
                     for e in StrategyMemory(path).episodes]
    assert mem.recalibrate() == 3


def test_playbook_builder_multi_baby_dragon_camps():
    army = BB_ARMY + [slot("baby_dragon_2", count=1)]
    for stage in (1, 2):
        txt = select_pro_playbook("builder", bb_base(), army, stage=stage)
        assert len(txt) <= 320 and "Tantrum" in txt
    assert "Tantrum" not in select_pro_playbook("builder", bb_base(), BB_ARMY)


# ---------- StrategyMemory ----------

def _record(mem, mode="home", army=None, base=None, plan=None, **kw):
    army = army if army is not None else sample_army()
    base = base if base is not None else sample_base()
    plan = plan if plan is not None else _plan(Action(0, "deploy", "valkyrie", (700, 300), 6),
                                               Action(0, "deploy", "valkyrie", (1550, 200), 6))
    return mem.record_episode(mode=mode, base=base, army=army, plan=plan, **kw)


def test_record_and_reload(tmp_path):
    path = tmp_path / "sub" / "mem.json"
    mem = StrategyMemory(path)
    ep = _record(mem, stars=3, destruction_pct=100)
    assert isinstance(ep, BattleEpisode)
    assert ep.army_signature == "barbarian_king:1,clan_castle:1,lightning:3,rage:2,valkyrie:12,wall_wrecker:1,wizard:8"
    assert ep.score == 1.0 and ep.lesson.startswith("PROVEN: two_side_funnel TL+TR")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["version"] == 1 and len(data["episodes"]) == 1
    assert not [p for p in path.parent.iterdir() if p.suffix == ".tmp"]
    again = StrategyMemory(path)
    assert again.episodes == [ep]


def test_corrupt_json_recovers(tmp_path, caplog):
    path = tmp_path / "mem.json"
    path.write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        mem = StrategyMemory(path)
    assert mem.episodes == []
    assert any("tidak terbaca" in r.message for r in caplog.records)
    _record(mem, stars=1, destruction_pct=40)
    assert len(StrategyMemory(path).episodes) == 1


def test_bad_entries_skipped(tmp_path):
    path = tmp_path / "mem.json"
    mem = StrategyMemory(path)
    _record(mem, stars=2, destruction_pct=70)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["episodes"].append({"mode": "home"})
    data["episodes"].append("garbage")
    path.write_text(json.dumps(data), encoding="utf-8")
    assert len(StrategyMemory(path).episodes) == 1


def test_max_episodes_pruning(tmp_path):
    path = tmp_path / "mem.json"
    mem = StrategyMemory(path, max_episodes=3)
    for pct in (10, 20, 30, 40, 50):
        _record(mem, destruction_pct=pct)
    assert [e.destruction_pct for e in mem.episodes] == [30, 40, 50]
    assert len(json.loads(path.read_text(encoding="utf-8"))["episodes"]) == 3
    assert [e.destruction_pct for e in StrategyMemory(path, max_episodes=2).episodes] == [40, 50]


def test_disabled_is_noop(tmp_path):
    path = tmp_path / "mem.json"
    mem = StrategyMemory(path, enabled=False)
    assert _record(mem, stars=3, destruction_pct=100) is None
    assert mem.episodes == [] and not path.exists()
    txt = mem.recall_for_prompt("home", sample_base(), sample_army())
    assert "MENANG" not in txt and len(txt) <= 750


def test_path_none_in_memory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mem = StrategyMemory(None)
    _record(mem, stars=3, destruction_pct=100)
    assert len(mem.episodes) == 1
    assert list(tmp_path.iterdir()) == []


def test_record_with_none_inputs():
    mem = StrategyMemory(None)
    ep = mem.record_episode(mode="builder", base=None, army=None, plan=None, fallback=True)
    assert ep is not None and ep.army_signature == "" and ep.base_signature == "unknown"
    assert ep.entry_sides == [] and ep.spread_style == "single_point"


# ---------- recall ----------

def _seed_home(mem):
    b = sample_base()
    two = _plan(Action(0, "deploy", "valkyrie", (700, 300), 6), Action(0, "deploy", "valkyrie", (1550, 200), 6),
                Action(5000, "hero_ability", "barbarian_king"))
    one = _plan(Action(0, "deploy", "valkyrie", (700, 780), 12))
    _record(mem, plan=two, stars=3, destruction_pct=100)
    _record(mem, plan=one, stars=0, destruction_pct=30)
    _record(mem, army=AIR_ARMY, plan=two, stars=2, destruction_pct=80)
    _record(mem, mode="builder", army=BB_ARMY, base=bb_base(), plan=one, destruction_pct=140)
    return b


def test_recall_win_avoid_stats():
    mem = StrategyMemory(None)
    b = _seed_home(mem)
    txt = mem.recall_for_prompt("home", b, sample_army())
    assert len(txt) <= 750
    lines = txt.splitlines()
    wins = [l for l in lines if l.startswith("MENANG:")]
    avoid = [l for l in lines if l.startswith("HINDARI:")]
    assert 1 <= len(wins) <= 2 and len(avoid) == 1
    assert "two_side_funnel TL+TR" in wins[0] and "100%" in wins[0]
    assert "AVOID: single_point on BL" in avoid[0] and "2-side funnel" in avoid[0]
    assert any(l.startswith("STAT n=3") for l in lines)
    assert "builder" not in txt and "140%" not in txt  # mode lain tidak bocor


def test_recall_prefers_similar_army():
    mem = StrategyMemory(None)
    b = sample_base()
    plan_tl = _plan(Action(0, "deploy", "dragon", (700, 300), 10), Action(0, "deploy", "dragon", (1550, 200), 1))
    plan_bl = _plan(Action(0, "deploy", "valkyrie", (700, 780), 6), Action(0, "deploy", "valkyrie", (1700, 780), 6))
    _record(mem, army=AIR_ARMY, plan=plan_tl, stars=3, destruction_pct=90)
    _record(mem, army=sample_army(), plan=plan_bl, stars=3, destruction_pct=100)
    txt = mem.recall_for_prompt("home", b, AIR_ARMY)
    first_win = next(l for l in txt.splitlines() if l.startswith("MENANG:"))
    assert "TL+TR" in first_win


def test_recall_no_stats_under_three():
    mem = StrategyMemory(None)
    _record(mem, stars=3, destruction_pct=100)
    txt = mem.recall_for_prompt("home", sample_base(), sample_army())
    assert "MENANG:" in txt and "STAT" not in txt


def test_recall_builder_prefers_stage():
    mem = StrategyMemory(None)
    b = bb_base()
    p = _plan(Action(0, "deploy", "boxer_giant", (700, 300)), Action(0, "deploy", "baby_dragon", (1550, 200)))
    _record(mem, mode="builder", army=BB_ARMY, base=b, plan=p, destruction_pct=120, stage=1)
    _record(mem, mode="builder", army=BB_ARMY, base=b, plan=p, destruction_pct=150, stars=4, stage=2,
            stages_played=2)
    txt = mem.recall_for_prompt("builder", b, BB_ARMY, stage=2)
    assert txt.splitlines()[0].startswith("STAGE2")
    first_win = next(l for l in txt.splitlines() if l.startswith("MENANG:"))
    assert "4★" in first_win


@pytest.mark.parametrize("max_chars", [0, 1, 50, 120, 300, 400, 750])
def test_recall_hard_cap(max_chars):
    mem = StrategyMemory(None)
    _seed_home(mem)
    for i in range(10):
        _record(mem, army=GROUND_ARMY, stars=i % 4, destruction_pct=10 * i)
    for mode, army, base in (("home", GROUND_ARMY, sample_base()), ("builder", BB_ARMY, bb_base())):
        assert len(mem.recall_for_prompt(mode, base, army, max_chars=max_chars)) <= max_chars


def test_recall_default_cap_many_episodes():
    mem = StrategyMemory(None)
    for i in range(60):
        _record(mem, army=GROUND_ARMY if i % 2 else AIR_ARMY, stars=i % 4, destruction_pct=(i * 7) % 101)
    txt = mem.recall_for_prompt("home", sample_base(), GROUND_ARMY)
    assert 0 < len(txt) <= 750


# ---------- report ----------

def test_report_empty_and_populated():
    mem = StrategyMemory(None)
    assert mem.report() == "Memori taktik (semua): kosong."
    assert "kosong" in mem.report("builder")
    _seed_home(mem)
    rep = mem.report("home")
    assert rep.startswith("Memori taktik (home): 3 episode, win 2/3")
    assert "STAT n=3" in rep and "Terbaik: PROVEN" in rep and "Terburuk: AVOID" in rep
    assert "4 episode" in mem.report()


# ---------- wiring prompt & LLMStrategy ----------

def test_build_messages_unchanged_without_memory():
    b, a = sample_base(), sample_army()
    assert build_messages(b, a, b.spawn_points) == build_messages(b, a, b.spawn_points, memory_context="")
    assert MEMORY_HEADER not in build_messages(b, a, b.spawn_points)[0]["content"]


def test_build_messages_with_memory():
    b, a = sample_base(), sample_army()
    base_sys = build_messages(b, a, b.spawn_points)[0]["content"]
    sys = build_messages(b, a, b.spawn_points, memory_context="MENANG: x")[0]["content"]
    assert sys.startswith(base_sys)
    assert f"{MEMORY_HEADER}\nMENANG: x" in sys


def test_llm_strategy_injects_memory():
    mem = StrategyMemory(None)
    _seed_home(mem)
    llm = MockLLM(GOOD)
    strat = LLMStrategy(llm=llm, memory=mem)
    plan = strat.plan_attack(sample_base(), sample_army())
    assert strat.last_fallback_reason is None and plan.actions
    system = llm.calls[0][0][0]["content"]
    assert MEMORY_HEADER in system and "MENANG:" in system
    assert strat.last_memory_context and strat.last_memory_context in system


def test_llm_strategy_without_memory_identical():
    b, a = sample_base(), sample_army()
    l1, l2 = MockLLM(GOOD), MockLLM(GOOD)
    p1 = LLMStrategy(llm=l1).plan_attack(b, a)
    p2 = LLMStrategy(llm=l2, memory=None).plan_attack(b, a)
    assert l1.calls[0][0] == l2.calls[0][0]
    assert MEMORY_HEADER not in l1.calls[0][0][0]["content"]
    assert p1 == p2


class _BrokenMemory:
    def recall_for_prompt(self, *a, **k):
        raise RuntimeError("disk meledak")


def test_llm_strategy_survives_broken_memory(caplog):
    llm = MockLLM(GOOD)
    strat = LLMStrategy(llm=llm, memory=_BrokenMemory())
    with caplog.at_level(logging.WARNING):
        plan = strat.plan_attack(sample_base(), sample_army())
    assert strat.last_fallback_reason is None and plan.actions
    assert MEMORY_HEADER not in llm.calls[0][0][0]["content"]
    assert any("recall gagal" in r.message for r in caplog.records)


def test_safe_recall_odd_inputs():
    assert safe_recall(None, "home", sample_base(), []) == ""
    assert safe_recall(object(), "home", sample_base(), []) == ""

    class Weird:
        def recall_for_prompt(self, *a, **k):
            return 123

    assert safe_recall(Weird(), "home", sample_base(), []) == ""
