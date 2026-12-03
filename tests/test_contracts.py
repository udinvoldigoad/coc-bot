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
    base = BaseAnalysis(screen_size=(2400, 1080), town_hall=None, zoom_ok=True, hidden_bottom=True)
    assert base.loot == Loot()


@pytest.mark.parametrize(
    "kwargs",
    [dict(), dict(zoom_ok=True), dict(hidden_bottom=True)],
)
def test_base_analysis_requires_zoom_flags(kwargs):
    with pytest.raises(TypeError):
        BaseAnalysis(screen_size=(2400, 1080), town_hall=None, **kwargs)  # type: ignore[call-arg]


def test_base_analysis_zoom_flags_independent():
    base = BaseAnalysis((2400, 1080), None, zoom_ok=False, hidden_bottom=False)
    assert (base.zoom_ok, base.hidden_bottom) == (False, False)
    base = BaseAnalysis((2400, 1080), None, zoom_ok=True, hidden_bottom=True)
    assert (base.zoom_ok, base.hidden_bottom) == (True, True)
    assert not hasattr(base, "fully_visible")


def test_spawn_points_on_side():
    base = BaseAnalysis(
        screen_size=(2400, 1080),
        town_hall=None,
        zoom_ok=True,
        hidden_bottom=False,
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


# ---------- ArmySlot.ability_ready ----------

def test_ability_ready_default_none():
    assert ArmySlot("valkyrie", "troop", 5, (0, 0)).ability_ready is None
    assert ArmySlot("barbarian_king", "hero", 1, (0, 0)).ability_ready is None


@pytest.mark.parametrize("value", [True, False])
def test_ability_ready_allowed_for_hero(value):
    slot = ArmySlot("archer_queen", "hero", 0, (0, 0), ready=False, ability_ready=value)
    assert slot.ability_ready is value
    assert slot.ready is False  # ready & ability_ready independen


@pytest.mark.parametrize("kind", ["troop", "spell", "siege", "clan_castle"])
def test_ability_ready_rejected_for_non_hero(kind):
    with pytest.raises(ValueError):
        ArmySlot("x", kind, 1, (0, 0), ability_ready=True)


# ---------- ScreenProfile ----------

from core.contracts import REFERENCE_SIZE, Corner, ScreenProfile  # noqa: E402


def test_profile_reference_is_identity():
    prof = ScreenProfile(REFERENCE_SIZE)
    assert prof.scale == 1.0
    for p in [(0, 0), (100, 1000), (2300, 50), (2399, 1079), (1200, 540)]:
        assert prof.to_screen(p) == p


def test_profile_nearest_corner():
    prof = ScreenProfile(REFERENCE_SIZE)
    assert prof.nearest_corner((10, 10)) == Corner.TOP_LEFT
    assert prof.nearest_corner((2390, 10)) == Corner.TOP_RIGHT
    assert prof.nearest_corner((10, 1070)) == Corner.BOTTOM_LEFT
    assert prof.nearest_corner((2390, 1070)) == Corner.BOTTOM_RIGHT


def test_profile_wider_ratio_keeps_corner_distance():
    # 16:9 dengan tinggi sama -> skala 1.0, tombol kanan bawah tetap 100px dari sudut
    prof = ScreenProfile((1920, 1080))
    assert prof.scale == 1.0
    assert prof.to_screen((2300, 1000)) == (1820, 1000)
    assert prof.to_screen((100, 1000)) == (100, 1000)


def test_profile_half_resolution():
    prof = ScreenProfile((1200, 540))
    assert prof.scale == 0.5
    assert prof.to_screen((2300, 1000)) == (1150, 500)
    assert prof.to_screen((100, 80)) == (50, 40)


def test_profile_explicit_corner_overrides_nearest():
    prof = ScreenProfile((1920, 1080))
    # titik x=1300 terdekat ke kanan, tapi bar army dijangkar ke kiri
    assert prof.to_screen((1300, 1000), Corner.BOTTOM_LEFT) == (1300, 1000)
    assert prof.to_screen((1300, 1000)) == (820, 1000)


def test_profile_insets_and_ui_scale():
    prof = ScreenProfile((2400, 1080), ui_scale=0.8, insets=(60, 0, 0, 0))
    assert prof.scale == 0.8
    assert prof.to_screen((100, 100), Corner.TOP_LEFT) == (140, 80)
    assert prof.to_screen((2300, 1000), Corner.BOTTOM_RIGHT) == (2320, 1016)


def test_profile_default_scale_uses_safe_height():
    prof = ScreenProfile((2400, 1080), insets=(0, 54, 0, 0))
    assert prof.scale == pytest.approx(0.95)


def test_profile_template_scales_sorted_and_scaled():
    prof = ScreenProfile((1200, 540), template_scale_factors=(1.1, 0.9, 1.0))
    assert prof.template_scales() == pytest.approx([0.45, 0.5, 0.55])


def test_profile_is_frozen():
    prof = ScreenProfile(REFERENCE_SIZE)
    with pytest.raises(AttributeError):
        prof.ui_scale = 2.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(screen_size=(0, 1080)),
        dict(screen_size=(2400, 1080), ui_scale=0),
        dict(screen_size=(2400, 1080), insets=(-1, 0, 0, 0)),
        dict(screen_size=(2400, 1080), insets=(0, 600, 0, 600)),
        dict(screen_size=(2400, 1080), template_scale_factors=()),
        dict(screen_size=(2400, 1080), template_scale_factors=(1.0, -0.5)),
    ],
)
def test_profile_validation(kwargs):
    with pytest.raises(ValueError):
        ScreenProfile(**kwargs)


# ---------- Device.zoom_out / pan ----------

@pytest.mark.parametrize("method", ["zoom_out", "pan"])
def test_device_protocol_declares_camera_methods(method):
    from core.contracts import Device

    assert method in Device.__dict__
