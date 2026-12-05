"""Builder Base (Desa Tukang): katalog APK 19.32.4, kontrak, dan strategy engine."""

from .catalog import (BB_BUILDINGS, BB_HEROES, BB_TROOPS, BB_UNITS, bb_deploy_wave, has_active_ability,
                      is_air_army, lookup_bb_building, lookup_bb_unit)
from .contracts import BBBattleContext, BBBuildingInfo, BBStage, BBStrategyProtocol, BBUnitInfo
from .strategy import BBStrategy, bb_rule_based_plan, build_bb_messages, parse_bb_plan, pick_bb_side

__all__ = [
    "BB_BUILDINGS", "BB_HEROES", "BB_TROOPS", "BB_UNITS", "BBBattleContext", "BBBuildingInfo", "BBStage",
    "BBStrategy", "BBStrategyProtocol", "BBUnitInfo", "bb_deploy_wave", "bb_rule_based_plan",
    "build_bb_messages", "has_active_ability", "is_air_army", "lookup_bb_building", "lookup_bb_unit",
    "parse_bb_plan", "pick_bb_side",
]
