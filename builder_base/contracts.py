"""Tipe khusus Builder Base, kompatibel dengan `core/contracts.py` (tanpa mengubahnya).

Data battle tetap memakai tipe core: `BaseAnalysis`, `ArmySlot`, `BattlePlan`, `Action`.
Active ability troop BB dijadwalkan sebagai `Action(type="hero_ability", unit=slot)`:
executor men-tap `slot.slot_pos` untuk tipe itu, yang di game memicu ability baik untuk
hero maupun troop ber-active-ability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from core.contracts import ArmySlot, BaseAnalysis, BattlePlan

BBStage = Literal[1, 2]
BBUnitKind = Literal["troop", "hero"]
BBMovement = Literal["ground", "air"]
BBPreferredTarget = Literal["any", "defense", "wall"]
BBRole = Literal["tank", "wall_breaker", "ranged_dps", "air_dps", "swarm", "hybrid", "hero"]
BBBuildingCategory = Literal["core", "anti_ground", "anti_air", "dual_defense", "resource", "support"]


@dataclass(frozen=True)
class BBUnitInfo:
    """Satu troop/hero Builder Base.

    `deploy_wave`: 0 = tank/opener, 1 = wall_breaker/hero, 2 = dps/support.
    `ability_delay_ms`: override jeda deploy -> aktivasi ability (None = default config).
    `housing_space`: HousingSpace APK (hero: bobot simulasi, bukan biaya kamp).
    """

    name: str
    internal_name: str
    display_en: str
    display_id: str
    kind: BBUnitKind
    movement: BBMovement
    preferred_target: BBPreferredTarget
    role: BBRole
    has_active_ability: bool
    ability_name: str | None
    ability_delay_ms: int | None
    deploy_wave: int
    housing_space: int = 0

    def __post_init__(self) -> None:
        if self.deploy_wave not in (0, 1, 2):
            raise ValueError(f"deploy_wave harus 0..2, dapat {self.deploy_wave}")
        if self.has_active_ability != (self.ability_name is not None):
            raise ValueError(f"{self.name}: has_active_ability tidak cocok dengan ability_name")


@dataclass(frozen=True)
class BBBuildingInfo:
    """Satu bangunan Builder Base. Threat 0..3 terhadap unit ground / air."""

    name: str
    internal_name: str
    category: BBBuildingCategory
    threat_ground: int
    threat_air: int

    def __post_init__(self) -> None:
        if not (0 <= self.threat_ground <= 3 and 0 <= self.threat_air <= 3):
            raise ValueError(f"{self.name}: threat harus 0..3")


@dataclass(frozen=True)
class BBBattleContext:
    stage: BBStage = 1
    bh_level: int | None = None
    fast_deploy: bool = False

    def __post_init__(self) -> None:
        if self.stage not in (1, 2):
            raise ValueError(f"stage harus 1 atau 2, dapat {self.stage}")


@runtime_checkable
class BBStrategyProtocol(Protocol):
    """Strategy Builder Base. `plan_attack` = `plan_stage(..., stage=1)` (kompatibel core.Strategy)."""

    def plan_stage(self, base: BaseAnalysis, army: list[ArmySlot], stage: BBStage = 1) -> BattlePlan: ...
    def plan_attack(self, base: BaseAnalysis, army: list[ArmySlot]) -> BattlePlan: ...
