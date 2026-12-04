"""T13: zap per Air Defense dari data wiki (strategy/game_data.py), bukan hardcode."""

from __future__ import annotations

import dataclasses
import json
import logging

import pytest

from core.contracts import BBox, Detection
from core.fakes import sample_army, sample_base
from strategy import config, game_data, notes, rule_based_plan
from strategy.geometry import usable_spawn_points
from strategy.parse import parse_plan


@pytest.fixture(autouse=True)
def hermetic(monkeypatch):
    monkeypatch.setattr(config, "ENV_FILES", ())
    monkeypatch.setattr(notes, "_unverified_logged", False)


def _ad(x, y):
    return Detection("AirDefense", BBox(x - 35, y - 35, 70, 70), 0.9)


def _base(n_ads=2, th_label="TownHall"):
    b = sample_base()
    ads = [_ad(900, 330), _ad(1500, 700)][:n_ads]  # deploy TL -> (900,330) paling dekat
    wt = Detection("WizardTower", BBox(1270, 570, 60, 60), 0.8)
    th = dataclasses.replace(b.town_hall, label=th_label)
    return dataclasses.replace(b, defenses=[wt, *reversed(ads)], town_hall=th)


def _army(n):
    return [dataclasses.replace(s, count=n) if s.name == "lightning" else s for s in sample_army()]


def _plan(b, army, target="TH"):
    n = next(s.count for s in army if s.name == "lightning")
    text = json.dumps({"reasoning": "t", "actions": [
        {"t_ms": 0, "type": "deploy", "unit": "valkyrie", "side": "TL", "count": 10},
        {"t_ms": 2500, "type": "spell", "unit": "lightning", "target": target, "count": n},
    ]})
    acts = parse_plan(text, b, army, usable_spawn_points(b, army)).actions
    return [a for a in acts if a.unit == "lightning"]


# ---------- tabel wiki + ceil ----------

def test_wiki_tables_exact_values():
    assert game_data.LIGHTNING_DAMAGE[8] == 480
    assert [game_data.AIR_DEFENSE[lv][0] for lv in (7, 8, 9)] == [1100, 1210, 1300]
    assert [game_data.max_air_defense_level(th) for th in (9, 10, 11)] == [7, 8, 9]
    assert config.LIGHTNING_SPELL_LEVEL == 8 and config.LIGHTNING_AD_VERIFIED_LIVE is False
    assert config.LIGHTNING_SINGLE_SPARE_TO_AD is True
    assert not hasattr(config, "LIGHTNING_PER_AD")


@pytest.mark.parametrize("th,lightning_level,expected", [
    (9, 8, 3),    # ceil(1100 / 480)
    (10, 8, 3),   # ceil(1210 / 480)
    (11, 8, 3),   # ceil(1300 / 480)
    (9, 6, 4),    # ceil(1100 / 320)
    (11, 7, 4),   # ceil(1300 / 400)
    (11, 9, 3),   # ceil(1300 / 560)
    (12, 8, 3),   # ceil(1400 / 480)
    (13, 8, 4),   # ceil(1500 / 480)
])
def test_zaps_ceil_from_table(th, lightning_level, expected):
    hp = game_data.air_defense_hp(th)
    assert game_data.zaps_per_air_defense(th, lightning_level) == expected == -(-hp // game_data.LIGHTNING_DAMAGE[lightning_level])


def test_th_level_from_label_optional():
    assert game_data.th_level_from_label("TownHall") is None
    assert game_data.th_level_from_label("TownHall10") == 10
    assert game_data.th_level_from_label("TownHall_9") == 9
    assert game_data.th_level_from_label(None) is None


def test_unknown_or_missing_th_assumes_th11():
    b = _base()
    assert notes.ad_zaps_needed(b) == (3, 11, False)
    assert notes.ad_zaps_needed(dataclasses.replace(b, town_hall=None)) == (3, 11, False)
    assert notes.ad_zaps_needed(b, th_level=9) == (3, 9, True)
    assert notes.ad_zaps_needed(_base(th_label="TownHall10")) == (3, 10, True)


def test_lightning_level_changes_need(monkeypatch):
    monkeypatch.setattr(config, "LIGHTNING_SPELL_LEVEL", 7)
    assert notes.ad_zaps_needed(_base())[0] == 4  # ceil(1300 / 400), TH11 asumsi


# ---------- alokasi di plan ----------

def test_single_spare_focused_on_first_ad():
    for n_ads in (1, 2):
        b = _base(n_ads=n_ads)
        zaps = _plan(b, _army(4))  # butuh 3, sisa 1 -> digabung ke AD pertama (0 sebar)
        assert [(a.pos, a.count, a.note) for a in zaps] == [
            ((900, 330), 4, "lightning ke AD (+1 cadangan)"),
        ]
    b2 = _base(n_ads=2)
    zaps7 = _plan(b2, _army(7))  # 2 AD butuh 6, sisa 1 -> AD pertama 4, AD kedua 3
    assert [(a.pos, a.count, a.note) for a in zaps7] == [
        ((900, 330), 4, "lightning ke AD (+1 cadangan)"),
        ((1500, 700), 3, "lightning ke AD"),
    ]


def test_single_spare_split_when_flag_disabled(monkeypatch):
    monkeypatch.setattr(config, "LIGHTNING_SINGLE_SPARE_TO_AD", False)
    b = _base(n_ads=2)
    zaps = _plan(b, _army(4))
    assert [(a.pos, a.count, a.note) for a in zaps] == [
        ((900, 330), 3, "lightning ke AD"),
        (b.town_hall.bbox.center, 1, "lightning sisa ke TH: AD butuh 3, sisa 1"),
    ]


def test_enough_for_one_ad_rest_not_enough_for_second():
    b = _base(n_ads=2)
    zaps = _plan(b, _army(5))  # butuh 3: AD1 dapat 3, sisa 2 < 3 -> target lain (TH dari LLM)
    assert [(a.pos, a.count, a.note) for a in zaps] == [
        ((900, 330), 3, "lightning ke AD"),
        (b.town_hall.bbox.center, 2, "lightning sisa ke TH: AD butuh 3, sisa 2"),
    ]
    assert zaps[0].t_ms == 2500 and zaps[1].t_ms > zaps[0].t_ms


def test_enough_for_two_ads():
    b = _base(n_ads=2)
    zaps = _plan(b, _army(6))
    assert [(a.pos, a.count) for a in zaps] == [((900, 330), 3), ((1500, 700), 3)]
    assert all(a.note == "lightning ke AD" for a in zaps)


def test_more_than_all_ads_rest_to_other_target():
    b = _base(n_ads=1)
    zaps = _plan(b, _army(5))
    assert [(a.pos, a.count, a.note) for a in zaps] == [
        ((900, 330), 3, "lightning ke AD"),
        (b.town_hall.bbox.center, 2, "lightning sisa ke TH: semua AD dapat 3"),
    ]


def test_not_enough_lightning_not_to_ad():
    b = _base(n_ads=2)
    zaps = _plan(b, _army(2), target="TH")
    assert [(a.pos, a.count, a.note) for a in zaps] == [
        (b.town_hall.bbox.center, 2, "lightning bukan ke AD: butuh 3, ada 2")]


def test_not_enough_and_llm_targeted_ad_moves_to_other_defense():
    b = _base(n_ads=2)
    idx = next(i for i, d in enumerate(b.defenses) if d.bbox.center == (900, 330))
    zaps = _plan(b, _army(2), target=f"D{idx}")
    assert len(zaps) == 1
    assert zaps[0].pos == b.defenses[0].bbox.center  # WizardTower, bukan AD
    assert zaps[0].note == "lightning bukan ke AD: butuh 3, ada 2"


def test_rule_based_not_enough_lightning(monkeypatch):
    monkeypatch.setattr(config, "LIGHTNING_SPELL_LEVEL", 6)  # TH11: ceil(1300/320) = 5 > 3
    b = _base(n_ads=1)
    plan = rule_based_plan(b, sample_army())
    (zap,) = [a for a in plan.actions if a.unit == "lightning"]
    assert zap.pos == b.defenses[0].bbox.center and zap.count == 3  # WizardTower
    assert zap.note == "lightning bukan ke AD: butuh 5, ada 3"


def test_unverified_logged_once(caplog):
    b = _base()
    with caplog.at_level(logging.WARNING, logger="strategy.notes"):
        _plan(b, _army(3))
        _plan(b, _army(3))
    msgs = [r.message for r in caplog.records if "BELUM diverifikasi" in r.message]
    assert len(msgs) == 1 and "3 zap" in msgs[0] and "TH11" in msgs[0]
