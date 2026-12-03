from core.contracts import Action, BattlePlan, BBox


def test_bbox_center():
    assert BBox(10, 20, 100, 50).center == (60, 45)


def test_plan_holds_actions():
    plan = BattlePlan(actions=[Action(t_ms=0, type="spell", unit="lightning", pos=(1550, 350))])
    assert plan.actions[0].unit == "lightning"
