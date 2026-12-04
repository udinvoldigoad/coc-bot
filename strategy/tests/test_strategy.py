"""Test strategy: mock LLM, tanpa .env dan tanpa panggilan API asli."""

from __future__ import annotations

import dataclasses
import json
import logging
import time

import pytest

from core.contracts import Action, BattlePlan, Side, SpawnPoint, Strategy
from core.fakes import sample_army, sample_base
from strategy import LLMStrategy, rule_based_plan
from strategy import config
from strategy.geometry import path_point, usable_spawn_points
from strategy.llm import LLMConfigError, LLMResponse, make_openai_llm, resolve_timeout
from strategy.parse import PlanError, extract_json, parse_plan
from strategy.prompt import build_messages


class MockLLM:
    """Mengembalikan jawaban berurutan; elemen Exception dilempar."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[tuple[list[dict], float]] = []

    def __call__(self, messages, timeout):
        self.calls.append((messages, timeout))
        r = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        if isinstance(r, BaseException):
            raise r
        return r


def plan_json(actions, reasoning="tes"):
    return json.dumps({"reasoning": reasoning, "actions": actions})


GOOD = plan_json([
    {"t_ms": 0, "type": "deploy", "unit": "valkyrie", "spawn_id": 4, "count": 6},
    {"t_ms": 0, "type": "deploy", "unit": "valkyrie", "spawn_id": 5, "count": 6},
    {"t_ms": 500, "type": "deploy", "unit": "wall_wrecker", "spawn_id": 4},
    {"t_ms": 2000, "type": "deploy", "unit": "barbarian_king", "spawn_id": 5},
    {"t_ms": 3000, "type": "spell", "unit": "rage", "target": "PATH1", "count": 1},
    {"t_ms": 3500, "type": "spell", "unit": "lightning", "target": "D1", "count": 3},
    {"t_ms": 6000, "type": "hero_ability", "unit": "barbarian_king"},
])


@pytest.fixture(autouse=True)
def no_hud_mask(request, monkeypatch):
    """Koordinat sintetis di file ini sengaja tidak memperhitungkan HUD; mask diuji di
    test_hud.py. Test fixture asli (test_real_*) tetap memakai mask."""
    if not request.node.name.startswith("test_real"):
        monkeypatch.setattr(config, "HUD_MASK_REF", ())


@pytest.fixture(autouse=True)
def hermetic_env(monkeypatch):
    """Jangan baca .env asli; env LLM dikosongkan."""
    monkeypatch.setattr(config, "ENV_FILES", ())
    for k in (config.ENV_BASE_URL, config.ENV_API_KEY, config.ENV_MODEL, config.ENV_TIMEOUT,
              config.ENV_REASONING_EFFORT):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def base():
    return sample_base()


@pytest.fixture
def army():
    return sample_army()


def no_factory():
    raise AssertionError("factory tidak boleh dipanggil saat llm diberikan")


# ---------- jalur LLM ----------

def test_satisfies_strategy_protocol():
    s: Strategy = LLMStrategy(llm=MockLLM(GOOD))
    assert hasattr(s, "plan_attack")


def test_valid_llm_plan_maps_ids_to_coordinates(base, army):
    llm = MockLLM(GOOD)
    strat = LLMStrategy(llm=llm, llm_factory=no_factory)
    plan = strat.plan_attack(base, army)

    assert strat.last_fallback_reason is None
    assert len(llm.calls) == 1
    assert plan.reasoning == "tes"
    by_id = {sp.id: sp.pos for sp in base.spawn_points}
    deploys = [a for a in plan.actions if a.type == "deploy"]
    # spawn_id tunggal (format lama) disebar di sisinya: BL hanya 2 spawn -> titik sintetis
    valk = [a for a in deploys if a.unit == "valkyrie"]
    assert len(valk) == 10  # 2 deploy x 5 titik
    assert len({a.pos for a in valk}) == 5
    assert sum(a.count for a in deploys if a.unit == "valkyrie") == 12
    assert {a.pos for a in deploys if a.unit in ("wall_wrecker", "barbarian_king")} <= set(by_id.values())

    rage = next(a for a in plan.actions if a.unit == "rage")
    origin = ((by_id[4][0] + by_id[5][0]) // 2, (by_id[4][1] + by_id[5][1]) // 2)
    assert rage.pos == path_point(origin, base.core_center, 1)
    lightning = next(a for a in plan.actions if a.unit == "lightning")
    # base punya AirDefense (D0): lightning dioverride ke AD walau LLM memilih D1
    assert lightning.pos == base.defenses[0].bbox.center and lightning.note == "lightning ke AD"
    assert plan.actions[-1].type == "end"
    assert plan.actions[-1].t_ms == 6000


def test_path2_is_two_thirds(base, army):
    text = plan_json([
        {"t_ms": 0, "type": "deploy", "unit": "valkyrie", "spawn_id": 0, "count": 1},
        {"t_ms": 0, "type": "deploy", "unit": "valkyrie", "spawn_id": 0, "count": 1},
        {"t_ms": 0, "type": "deploy", "unit": "wizard", "spawn_id": 2, "count": 1},
        {"t_ms": 100, "type": "spell", "unit": "rage", "target": "path2"},
    ])
    plan = parse_plan(text, base, army, base.spawn_points).actions
    origin = base.spawn_points[0].pos  # sisi utama TOP_LEFT (2 deploy), spawn 0 saja
    assert plan[-2].pos == path_point(origin, base.core_center, 2)


def test_actions_sorted_by_t_ms(base, army):
    text = plan_json([
        {"t_ms": 3000, "type": "spell", "unit": "lightning", "target": "TH"},
        {"t_ms": 0, "type": "deploy", "unit": "wizard", "spawn_id": 1, "count": 2},
    ])
    plan = parse_plan(text, base, army, base.spawn_points)
    # wizard count 2 disebar ke 2 spawn TL (jeda SPREAD_STEP_MS)
    assert [a.t_ms for a in plan.actions] == [0, config.SPREAD_STEP_MS, 3000, 3000]
    # 1 lightning < zap yang dibutuhkan untuk 1 AD (3): tetap ke TH
    assert plan.actions[2].pos == base.town_hall.bbox.center
    assert plan.actions[2].note.startswith("lightning bukan ke AD")
    BattlePlan(plan.actions)  # tidak menurun


@pytest.mark.parametrize("prefix, suffix", [
    ("```json\n", "\n```"),
    ("Ini plannya:\n", "\nSemoga menang!"),
    ("<think>pakai { sisi } kiri</think>", ""),
])
def test_extract_json_from_wrapped_text(prefix, suffix, base, army):
    text = prefix + GOOD + suffix
    plan = LLMStrategy(llm=MockLLM(text)).plan_attack(base, army)
    assert plan.reasoning == "tes"


def test_retry_once_then_valid(base, army):
    llm = MockLLM("bukan json", GOOD)
    strat = LLMStrategy(llm=llm)
    plan = strat.plan_attack(base, army)
    assert strat.last_fallback_reason is None
    assert len(llm.calls) == 2
    retry_msgs = llm.calls[1][0]
    assert retry_msgs[-2] == {"role": "assistant", "content": "bukan json"}
    assert "tidak valid" in retry_msgs[-1]["content"]
    assert plan.reasoning == "tes"


def test_invalid_after_retry_falls_back(base, army, caplog):
    llm = MockLLM("{rusak", '{"actions": "x"}')
    strat = LLMStrategy(llm=llm)
    with caplog.at_level(logging.WARNING, logger="strategy.planner"):
        plan = strat.plan_attack(base, army)
    assert len(llm.calls) == 2
    assert "invalid setelah 1 retry" in strat.last_fallback_reason
    assert "fallback rule-based" in plan.reasoning
    assert any("fallback rule-based" in r.message for r in caplog.records)


def test_request_error_falls_back_without_retry(base, army):
    llm = MockLLM(ConnectionError("down"))
    strat = LLMStrategy(llm=llm)
    plan = strat.plan_attack(base, army)
    assert len(llm.calls) == 1
    assert "request LLM gagal" in strat.last_fallback_reason
    assert "ConnectionError" in plan.reasoning


def test_sdk_timeout_error_falls_back(base, army):
    class APITimeoutError(Exception):
        pass

    strat = LLMStrategy(llm=MockLLM(APITimeoutError("lambat")))
    strat.plan_attack(base, army)
    assert strat.last_fallback_reason.startswith("timeout")


def test_hard_deadline_when_llm_hangs(base, army):
    def slow(messages, timeout):
        time.sleep(3)
        return GOOD

    strat = LLMStrategy(llm=slow, total_timeout_s=1.2)
    t0 = time.monotonic()
    plan = strat.plan_attack(base, army)
    assert time.monotonic() - t0 < 2.0
    assert strat.last_fallback_reason.startswith("timeout")
    assert any(a.type == "deploy" for a in plan.actions)


def test_timeout_passed_is_remaining_budget(base, army):
    llm = MockLLM("x", GOOD)
    LLMStrategy(llm=llm, total_timeout_s=10).plan_attack(base, army)
    t1, t2 = llm.calls[0][1], llm.calls[1][1]
    assert 9 < t1 <= 10 and t2 <= t1


def test_missing_env_falls_back(base, army):
    def factory(timeout_s):
        raise LLMConfigError("env belum diisi: LLM_BASE_URL")

    strat = LLMStrategy(llm_factory=factory)
    plan = strat.plan_attack(base, army)
    assert "env belum diisi" in strat.last_fallback_reason
    assert plan.actions[-1].type == "end"


def test_make_openai_llm_requires_env():
    with pytest.raises(LLMConfigError, match="LLM_BASE_URL"):
        make_openai_llm()


def _set_llm_env(monkeypatch):
    monkeypatch.setenv(config.ENV_BASE_URL, "http://localhost:1/v1")
    monkeypatch.setenv(config.ENV_API_KEY, "dummy")
    monkeypatch.setenv(config.ENV_MODEL, "combo-x")


def test_make_openai_llm_builds_client_without_network(monkeypatch):
    _set_llm_env(monkeypatch)
    assert callable(make_openai_llm())


class _FakeOpenAI:
    """Pengganti openai.OpenAI: merekam timeout & request, balas dengan usage."""

    instances: list["_FakeOpenAI"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.request_timeouts: list[float] = []
        self.requests: list[dict] = []
        _FakeOpenAI.instances.append(self)
        self.chat = self
        self.completions = self

    def with_options(self, timeout):
        self.request_timeouts.append(timeout)
        return self

    def create(self, **kwargs):
        from types import SimpleNamespace as NS
        self.requests.append(kwargs)
        return NS(choices=[NS(message=NS(content=GOOD))], usage=NS(prompt_tokens=321, completion_tokens=123))


@pytest.fixture
def fake_openai(monkeypatch):
    import openai
    _FakeOpenAI.instances = []
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    _set_llm_env(monkeypatch)
    return _FakeOpenAI


def test_client_timeout_follows_strategy_timeout(fake_openai, base, army):
    strat = LLMStrategy(total_timeout_s=17)
    plan = strat.plan_attack(base, army)
    client = fake_openai.instances[0]
    assert client.kwargs["timeout"] == 17
    assert client.kwargs["max_retries"] == 0
    assert 0 < client.request_timeouts[0] <= 17
    assert client.requests[0]["model"] == "combo-x"
    assert client.requests[0]["max_tokens"] == config.LLM_MAX_TOKENS == 600
    assert "response_format" not in client.requests[0]
    assert "reasoning_effort" not in client.requests[0]  # default: tidak dikirim
    assert strat.last_fallback_reason is None and plan.reasoning == "tes"


def test_reasoning_effort_env_opt_in(fake_openai, base, army, monkeypatch):
    monkeypatch.setenv(config.ENV_REASONING_EFFORT, "low")
    LLMStrategy().plan_attack(base, army)
    assert fake_openai.instances[0].requests[0]["reasoning_effort"] == "low"


def test_logs_attempt_time_and_tokens(fake_openai, base, army, caplog):
    with caplog.at_level(logging.INFO, logger="strategy.planner"):
        LLMStrategy().plan_attack(base, army)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("percobaan 1" in m and "in=321 out=123" in m and "valid" in m for m in msgs), msgs


def test_logs_invalid_attempt(base, army, caplog):
    with caplog.at_level(logging.INFO, logger="strategy.planner"):
        LLMStrategy(llm=MockLLM(LLMResponse("x", 10, 2), GOOD)).plan_attack(base, army)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("percobaan 1" in m and "in=10 out=2" in m and "invalid" in m for m in msgs), msgs
    assert any("percobaan 2" in m and "in=None out=None" in m for m in msgs), msgs


# ---------- timeout dari env ----------

def test_default_timeout_is_25():
    assert config.LLM_TOTAL_TIMEOUT_S == 25
    assert resolve_timeout() == 25
    assert LLMStrategy(llm=MockLLM(GOOD)).total_timeout_s == 25


def test_timeout_env_override(monkeypatch):
    monkeypatch.setenv(config.ENV_TIMEOUT, "12.5")
    assert LLMStrategy(llm=MockLLM(GOOD)).total_timeout_s == 12.5
    assert LLMStrategy(llm=MockLLM(GOOD), total_timeout_s=3).total_timeout_s == 3


@pytest.mark.parametrize("raw", ["abc", "0", "-5"])
def test_timeout_env_invalid_uses_default(monkeypatch, raw):
    monkeypatch.setenv(config.ENV_TIMEOUT, raw)
    assert resolve_timeout() == config.LLM_TOTAL_TIMEOUT_S


def test_factory_receives_timeout(base, army, monkeypatch):
    monkeypatch.setenv(config.ENV_TIMEOUT, "9")
    got = []

    def factory(timeout_s):
        got.append(timeout_s)
        return MockLLM(GOOD)

    LLMStrategy(llm_factory=factory).plan_attack(base, army)
    assert got == [9]


# ---------- validasi ----------

@pytest.mark.parametrize("action, msg", [
    ({"t_ms": 0, "type": "deploy", "unit": "valkyrie", "spawn_id": 99, "count": 1}, "spawn_id 99 tidak ada"),
    ({"t_ms": 0, "type": "deploy", "unit": "valkyrie", "pos": [10, 10], "count": 1}, "spawn_id None tidak ada"),
    ({"t_ms": 0, "type": "deploy", "unit": "golem", "spawn_id": 0}, "tidak ada di army"),
    ({"t_ms": 0, "type": "deploy", "unit": "archer_queen", "spawn_id": 0}, "tidak ready"),
    ({"t_ms": 0, "type": "deploy", "unit": "valkyrie", "spawn_id": 0, "count": 13}, "melebihi"),
    ({"t_ms": 0, "type": "deploy", "unit": "rage", "spawn_id": 0}, "adalah spell"),
    ({"t_ms": 0, "type": "spell", "unit": "valkyrie", "target": "TH"}, "bukan spell"),
    ({"t_ms": 0, "type": "spell", "unit": "lightning", "target": "D5"}, "D0..D1"),
    ({"t_ms": 0, "type": "spell", "unit": "lightning", "target": [100, 200]}, "target string"),
    ({"t_ms": 0, "type": "spell", "unit": "lightning", "target": "PATH1"}, "PATH hanya untuk"),
    ({"t_ms": 0, "type": "spell", "unit": "rage", "target": "PATH3"}, "PATH1..PATH2"),
    ({"t_ms": 0, "type": "hero_ability", "unit": "valkyrie"}, "hanya untuk hero"),
    ({"t_ms": 0, "type": "hero_ability", "unit": "barbarian_king"}, "sebelum hero itu di-deploy"),
    ({"t_ms": -1, "type": "wait"}, "t_ms"),
    ({"t_ms": 0, "type": "nuke"}, "tidak dikenal"),
])
def test_invalid_action_dropped(action, msg, base, army):
    """Action invalid dibuang (repair) dengan alasan; deploy valid tetap dipakai."""
    ok = {"t_ms": 0, "type": "deploy", "unit": "wizard", "spawn_id": 0, "count": 1}
    plan = parse_plan(plan_json([ok, action]), base, army, base.spawn_points)
    assert len(plan.dropped) == 1 and msg in plan.dropped[0], plan.dropped
    assert plan.dropped[0].startswith("actions[1]")
    assert [a.type for a in plan.actions] == ["deploy", "end"]


def test_plan_without_deploy_rejected(base, army):
    with pytest.raises(PlanError, match="minimal satu deploy"):
        parse_plan(plan_json([{"t_ms": 0, "type": "wait"}]), base, army, base.spawn_points)


def test_count_accumulates_across_actions(base, army):
    acts = [{"t_ms": 0, "type": "spell", "unit": "lightning", "target": "D0", "count": 2}] * 2
    acts = [{"t_ms": 0, "type": "deploy", "unit": "wizard", "spawn_id": 0}] + acts
    plan = parse_plan(plan_json(acts), base, army, base.spawn_points)
    assert len(plan.dropped) == 1 and "melebihi" in plan.dropped[0]
    assert [a.count for a in plan.actions if a.unit == "lightning"] == [2]  # yang pertama tetap


def test_extract_json_empty():
    with pytest.raises(PlanError):
        extract_json("   ")


# ---------- hidden_bottom ----------

def _base_with_covered_spawn():
    b = sample_base()
    covered = SpawnPoint(id=8, pos=(800, 960), side=Side.BOTTOM_LEFT)  # di area bar troop (y slot = 1000)
    return dataclasses.replace(b, spawn_points=[*b.spawn_points, covered])


def test_hidden_bottom_drops_spawns_under_troop_bar(army):
    b = _base_with_covered_spawn()
    assert 8 not in {sp.id for sp in usable_spawn_points(b, army)}
    visible = dataclasses.replace(b, hidden_bottom=False)
    assert 8 in {sp.id for sp in usable_spawn_points(visible, army)}


def test_hidden_bottom_spawn_not_in_prompt_and_rejected(army):
    b = _base_with_covered_spawn()
    spawns = usable_spawn_points(b, army)
    payload = json.loads(build_messages(b, army, spawns)[1]["content"])
    assert 8 not in [row[0] for row in payload["spawns"]]
    assert "hidden_bottom" in payload
    text = plan_json([{"t_ms": 0, "type": "deploy", "unit": "wizard", "spawn_id": 8}])
    with pytest.raises(PlanError, match="tertutup bar troop"):  # satu-satunya deploy -> tidak ada deploy valid
        parse_plan(text, b, army, spawns)


def test_rule_based_never_uses_covered_spawn(army):
    b = _base_with_covered_spawn()
    plan = rule_based_plan(b, army)
    assert (800, 960) not in {a.pos for a in plan.actions}


# ---------- rule-based ----------

def test_rule_based_attacks_from_weak_side(base, army):
    plan = rule_based_plan(base, army)
    weak = {sp.pos for sp in base.spawn_points_on(base.weak_side)}
    deploys = [a for a in plan.actions if a.type == "deploy"]
    singles = [a for a in deploys if a.unit not in ("valkyrie", "wizard")]
    assert singles and all(a.pos in weak for a in singles)
    # troop: titik sintetis di garis BL (x antara ujung kiri & kanan sisi, turun ke kanan)
    troops = [a for a in deploys if a.unit == "valkyrie"]
    assert len(troops) == 5 and all(abs(a.pos[0] - 775) < 200 for a in troops)
    assert "BOTTOM_LEFT" in plan.reasoning


def test_rule_based_order_and_counts(base, army):
    plan = rule_based_plan(base, army)
    deploys = [a for a in plan.actions if a.type == "deploy"]
    first_hero = min(a.t_ms for a in deploys if a.unit == "barbarian_king")
    last_troop = max(a.t_ms for a in deploys if a.unit in ("valkyrie", "wizard"))
    assert first_hero > last_troop
    assert sum(a.count for a in deploys if a.unit == "valkyrie") == 12
    assert all(a.unit != "archer_queen" for a in plan.actions)  # tidak ready
    assert any(a.type == "hero_ability" and a.unit == "barbarian_king" for a in plan.actions)
    assert plan.actions[-1].type == "end"


def test_rule_based_spells(base, army):
    plan = rule_based_plan(base, army)
    spells = {a.unit: a for a in plan.actions if a.type == "spell"}
    side = base.spawn_points_on(base.weak_side)
    origin = (sum(sp.pos[0] for sp in side) // len(side), sum(sp.pos[1] for sp in side) // len(side))
    assert spells["rage"].pos == path_point(origin, base.core_center, config.RULE_PATH_SPELL_INDEX["rage"])
    assert spells["lightning"].pos in {d.bbox.center for d in base.defenses}
    assert spells["lightning"].count == 3


def test_rule_based_side_without_weak_side(army):
    b = dataclasses.replace(sample_base(), weak_side=None)
    plan = rule_based_plan(b, army)
    assert any(a.type == "deploy" for a in plan.actions)


def test_rule_based_no_spawns(army):
    b = dataclasses.replace(sample_base(), spawn_points=[])
    plan = rule_based_plan(b, army)
    assert [a.type for a in plan.actions] == ["end"]


def test_llm_strategy_no_spawns_falls_back(army):
    b = dataclasses.replace(sample_base(), spawn_points=[])
    llm = MockLLM(GOOD)
    strat = LLMStrategy(llm=llm)
    strat.plan_attack(b, army)
    assert not llm.calls
    assert "spawn point" in strat.last_fallback_reason


@pytest.mark.parametrize("size", [(1600, 720), (3200, 1440)])
def test_other_resolutions(size):
    b, a = sample_base(size), sample_army(size)
    for plan in (rule_based_plan(b, a), LLMStrategy(llm=MockLLM(GOOD)).plan_attack(b, a)):
        w, h = size
        assert all(0 <= x < w and 0 <= y < h for x, y in (act.pos for act in plan.actions if act.pos))


# ---------- prompt ringkas / output pendek ----------

def test_prompt_only_sends_used_fields(base, army):
    msgs = build_messages(base, army, base.spawn_points)
    user = msgs[1]["content"]
    payload = json.loads(user)
    assert set(payload) == {"weak", "th", "core", "def", "spawns", "army", "hidden_bottom"}
    assert "archer_queen" not in user  # tidak ready
    assert "confidence" not in user and "loot" not in user and "slot_pos" not in user
    assert ": " not in user  # JSON tanpa spasi
    assert "Tanpa note" in msgs[0]["content"] and '"note"' not in msgs[0]["content"]
    assert "reasoning 1 kalimat" in msgs[0]["content"]
    assert f"Maks {config.LLM_MAX_ACTIONS} action" in msgs[0]["content"]


def test_llm_note_ignored_and_reasoning_shortened(base, army):
    text = plan_json(
        [{"t_ms": 0, "type": "deploy", "unit": "wizard", "spawn_id": 0,
          "note": "satu dua tiga empat lima enam tujuh delapan"}],
        reasoning="Kalimat satu. Kalimat dua! Kalimat tiga? Empat.",
    )
    plan = parse_plan(text, base, army, base.spawn_points)
    assert plan.actions[0].note == "wizard sisi TL 1/1"  # note LLM diabaikan, diisi kode
    assert plan.reasoning == "Kalimat satu."


def test_llm_end_dropped_single_end_appended(base, army):
    text = plan_json([
        {"t_ms": 0, "type": "deploy", "unit": "wizard", "spawn_id": 0},
        {"t_ms": 100, "type": "end"},
        {"t_ms": 900, "type": "wait"},
    ])
    plan = parse_plan(text, base, army, base.spawn_points)
    assert [a.type for a in plan.actions] == ["deploy", "wait", "end"]
    assert plan.actions[-1].t_ms == 900
