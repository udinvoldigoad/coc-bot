"""Builder Base (Desa Tukang): katalog APK 19.32.4, kontrak, strategy, vision, executor, dan pipeline."""

from .catalog import (BB_BUILDINGS, BB_HEROES, BB_TROOPS, BB_UNITS, bb_deploy_wave, has_active_ability,
                      is_air_army, lookup_bb_building, lookup_bb_unit)
from .contracts import BBBattleContext, BBBuildingInfo, BBStage, BBStrategyProtocol, BBUnitInfo
from .executor import BBExecutor
from .navigation import BBNavResult, bb_navigate_to_scouting, bb_tap_return_home
from .pipeline import (BB_LIVE_DETECTOR_REQUIRED, BB_NAV_DETECTOR_REQUIRED, BB_NOT_SCOUTING_MESSAGE, BBPipeline,
                       BBRunResult, build_bb_pipeline, run_bb_once)
from .screen_state import BBScreenObservation, BBScreenStateDetector
from .state_machine import BBBattleStateMachine, BBBotState, BBStateEvent, wait_stage_outcome
from .strategy import BBStrategy, bb_rule_based_plan, build_bb_messages, parse_bb_plan, pick_bb_side
from .vision import BBVision

__all__ = [
    "BB_BUILDINGS", "BB_HEROES", "BB_TROOPS", "BB_UNITS", "BBBattleContext", "BBBuildingInfo", "BBStage",
    "BBStrategy", "BBStrategyProtocol", "BBUnitInfo", "bb_deploy_wave", "bb_rule_based_plan",
    "build_bb_messages", "has_active_ability", "is_air_army", "lookup_bb_building", "lookup_bb_unit",
    "parse_bb_plan", "pick_bb_side",
    "BB_LIVE_DETECTOR_REQUIRED", "BB_NAV_DETECTOR_REQUIRED", "BB_NOT_SCOUTING_MESSAGE", "BBBattleStateMachine",
    "BBBotState", "BBExecutor", "BBNavResult", "BBPipeline", "BBRunResult", "BBScreenObservation",
    "BBScreenStateDetector", "BBStateEvent", "BBVision", "bb_navigate_to_scouting", "bb_tap_return_home",
    "build_bb_pipeline", "run_bb_once", "wait_stage_outcome",
]
