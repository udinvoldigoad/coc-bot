import pytest

from core.contracts import (
    Action,
    ArmySlot,
    BaseAnalysis,
    BattlePlan,
    BBox,
    Detection,
    Loot,
    Side,
    SpawnPoint,
)


def test_bbox_center():
    assert BBox(10, 20, 100, 50).center == (60, 45)


@pytest.mark.parametrize("w,h", [(0, 10), (10, 0), (-5, 10)])
def test_bbox_rejects_non_positive_size(w, h):
    with pytest.raises(ValueError):
        BBox(0, 0, w, h)


@pytest.mark.parametrize("conf", [-0.01, 1.01])
def test_detection_rejects_confidence_out_of_range(conf):
    with pytest.raises(ValueError):
        Detection("TownHall", BBox(0, 0, 10, 10), conf)


@pytest.mark.parametrize("conf", [0.0, 0.5, 1.0])
def test_detection_accepts_confidence_in_range(conf):
    assert Detection("TownHall", BBox(0, 0, 10, 10), conf).confidence == conf


def test_loot_defaults_zero_and_frozen():
    loot = Loot()
    assert (loot.gold, loot.elixir, loot.dark_elixir) == (0, 0, 0)
    with pytest.raises(AttributeError):
        loot.gold = 5  # type: ignore[misc]


def test_loot_rejects_negative():
    with pytest.raises(ValueError):
        Loot(gold=-1)


def test_base_analysis_default_loot():
    assert BaseAnalysis(screen_size=(2400, 1080), town_hall=None).loot == Loot()


def test_spawn_points_on_side():
    base = BaseAnalysis(
        screen_size=(2400, 1080),
        town_hall=None,
        spawn_points=[
            SpawnPoint(0, (1, 1), Side.TOP_LEFT),
            SpawnPoint(1, (2, 2), Side.BOTTOM_RIGHT),
            SpawnPoint(2, (3, 3), Side.TOP_LEFT),
        ],
    )
    assert [sp.id for sp in base.spawn_points_on(Side.TOP_LEFT)] == [0, 2]
    assert base.spawn_points_on(Side.TOP_RIGHT) == []


def test_army_slot_ready_default_and_clan_castle():
    slot = ArmySlot("clan_castle", "clan_castle", 1, (100, 1000))
    assert slot.ready is True
    assert ArmySlot("archer_queen", "hero", 1, (0, 0), ready=False).ready is False


def test_army_slot_rejects_negative_count():
    with pytest.raises(ValueError):
        ArmySlot("valkyrie", "troop", -1, (0, 0))


def test_plan_holds_actions():
    plan = BattlePlan(actions=[Action(t_ms=0, type="spell", unit="lightning", pos=(1550, 350))])
    assert plan.actions[0].unit == "lightning"


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(t_ms=0, type="deploy", unit="valkyrie"),           # pos hilang
        dict(t_ms=0, type="deploy", pos=(1, 1)),                # unit hilang
        dict(t_ms=0, type="spell", unit="rage"),                # pos hilang
        dict(t_ms=0, type="deploy", unit="v", pos=(1, 1), count=0),
        dict(t_ms=0, type="hero_ability"),                      # unit hilang
        dict(t_ms=-1, type="wait"),
    ],
)
def test_action_validation_rejects(kwargs):
    with pytest.raises(ValueError):
        Action(**kwargs)


def test_action_validation_accepts_minimal():
    Action(t_ms=0, type="wait")
    Action(t_ms=0, type="end")
    Action(t_ms=0, type="hero_ability", unit="barbarian_king")


def test_plan_rejects_decreasing_time():
    with pytest.raises(ValueError):
        BattlePlan([Action(1000, "wait"), Action(500, "end")])


def test_plan_allows_equal_time():
    BattlePlan([Action(500, "wait"), Action(500, "end")])
